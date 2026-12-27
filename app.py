import os
import math
import time
import requests
import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

import torch
import torch.nn as nn
import torch.nn.functional as F
import folium
import streamlit as st
from streamlit_folium import st_folium
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

st.set_page_config(
    page_title="Sikkim Universal DRL Waste Routing Simulator",
    layout="wide",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = "checkpoints/best_universal_hill_drl.pt"
os.makedirs("data/multi_town", exist_ok=True)

SIKKIM_REGIONS = {
    "Namchi (South — Municipal Council)": {
        "slug": "namchi",
        "coords": (27.1670, 88.3500),
        "radius": 4500,
        "notes": "Radial hill town climbing toward Solophok (Char Dham) and Samdruptse ridges.",
    },
    "Gangtok (East — State Capital)": {
        "slug": "gangtok",
        "coords": (27.3314, 88.6138),
        "radius": 4000,
        "notes": "Steep urban ridges with heavy tourist clusters around MG Marg and upper wards.",
    },
    "Gyalshing – Pelling (West Sikkim)": {
        "slug": "gyalshing_pelling",
        "coords": (27.2850, 88.2450),
        "radius": 5500,
        "notes": "Extreme vertical gradient climbing from lower Gyalshing up to Pelling ridge.",
    },
    "Mangan (North — Nagar Panchayat)": {
        "slug": "mangan",
        "coords": (27.5050, 88.5300),
        "radius": 5000,
        "notes": "Steep Teesta valley slopes with high monsoon landslide vulnerability.",
    },
    "Kalimpong (Darjeeling–Sikkim Border Ridge)": {
        "slug": "kalimpong",
        "coords": (27.0594, 88.4695),
        "radius": 4500,
        "notes": "Saddle-ridge hill town between Deolo and Durpin hills.",
    },
    "Singtam (Unseen Zero-Shot Valley Hub)": {
        "slug": "singtam",
        "coords": (27.2331, 88.4961),
        "radius": 4500,
        "notes": "Unseen test town: Teesta–Ranikhola confluence branching sharply up NH-10 and NH-510.",
    },
}


# ==============================================================================
# 1. UNIVERSAL MODEL ARCHITECTURE (Matches best_universal_hill_drl.pt)
# ==============================================================================
class UniversalEdgeEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim=256):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.edge_proj = nn.Linear(3, num_heads, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, embed_dim)
        )

    def forward(self, h, edge_feats):
        B, M, D = h.shape
        qkv = self.qkv(h).view(B, M, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        edge_bias = self.edge_proj(edge_feats).permute(0, 3, 1, 2)
        attn = F.softmax(attn_logits + edge_bias, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        h = self.norm1(h + self.out_proj(out))
        return self.norm2(h + self.ff(h))


class UniversalHillRoutingPolicy(nn.Module):
    def __init__(self, embed_dim=128, num_layers=3, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.node_embed = nn.Linear(6, embed_dim)
        self.encoder_layers = nn.ModuleList([
            UniversalEdgeEncoderLayer(embed_dim, num_heads, ff_dim=embed_dim * 2)
            for _ in range(num_layers)
        ])
        self.context_proj = nn.Linear(embed_dim * 2 + 3, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.step_bias_weight = nn.Parameter(torch.tensor(-0.6))

    def encode(self, batch):
        B, M = batch["demand_norm"].shape
        is_depot = torch.zeros(B, M, 1, device=batch["demand_norm"].device)
        is_depot[:, 0, 0] = 1.0

        node_feats = torch.cat([
            batch["rel_xy"],
            batch["elev_norm"].unsqueeze(-1),
            batch["elev_above_depot"].unsqueeze(-1),
            batch["demand_norm"].unsqueeze(-1),
            is_depot,
        ], dim=-1)

        d_norm = batch["dist"] / (batch["dist"].amax(dim=(-1, -2), keepdim=True) + 1e-6)
        u_norm = batch["uphill"] / (batch["uphill"].amax(dim=(-1, -2), keepdim=True) + 1e-6)
        dn_norm = batch["downhill"] / (batch["downhill"].amax(dim=(-1, -2), keepdim=True) + 1e-6)
        edge_feats = torch.stack([d_norm, u_norm, dn_norm], dim=-1)

        h = self.node_embed(node_feats)
        for layer in self.encoder_layers:
            h = layer(h, edge_feats)
        return h

    @torch.no_grad()
    def solve(self, batch, truck_mass, capacity, alpha, beta, trip_penalty=2.0, pomo_starts=10):
        B, M = batch["demand_norm"].shape
        dev = batch["demand_norm"].device
        K = min(pomo_starts, M - 1)
        BK = B * K

        h = self.encode(batch)
        h_k = h.repeat_interleave(K, dim=0)
        graph_ctx_k = h.mean(dim=1).repeat_interleave(K, dim=0)
        keys_k = self.key_proj(h).repeat_interleave(K, dim=0)
        demand_k = batch["demand_norm"].repeat_interleave(K, dim=0)
        dist_k = batch["dist"].repeat_interleave(K, dim=0)
        uphill_k = batch["uphill"].repeat_interleave(K, dim=0)

        batch_idx = torch.arange(BK, device=dev)
        visited = torch.zeros(BK, M, dtype=torch.bool, device=dev)
        visited[:, 0] = True
        cur_node = torch.zeros(BK, dtype=torch.long, device=dev)
        used_cap = torch.zeros(BK, device=dev)
        total_cost = torch.zeros(BK, device=dev)
        routes = [cur_node]

        first_actions = (torch.argsort(batch["elev_norm"][0, 1:], descending=True)[:K] + 1).repeat(B)
        beta_tensor = torch.full((BK, 1), float(beta) / 2.5, device=dev)

        for step in range(M * 2 + 6):
            all_done = visited[:, 1:].all(dim=-1)
            done = all_done & (cur_node == 0)
            if done.all():
                break

            exceeds_cap = (used_cap.unsqueeze(-1) + demand_k) > 1.0001
            invalid = visited | exceeds_cap
            invalid[:, 0] = (cur_node == 0) & (~all_done)

            if step == 0:
                action = first_actions
            else:
                cur_embed = h_k[batch_idx, cur_node]
                ctx_in = torch.cat([
                    graph_ctx_k, cur_embed,
                    (1.0 - used_cap).unsqueeze(-1),
                    used_cap.unsqueeze(-1),
                    beta_tensor,
                ], dim=-1)
                query = self.context_proj(ctx_in).unsqueeze(1)
                logits = torch.matmul(query, keys_k.transpose(-2, -1)).squeeze(1) / math.sqrt(self.embed_dim)

                cur_d, cur_u = dist_k[batch_idx, cur_node], uphill_k[batch_idx, cur_node]
                tons_now = (truck_mass + used_cap * capacity) / 1000.0
                dyn_cost = alpha * cur_d + beta * tons_now.unsqueeze(-1) * (cur_u / 100.0)
                logits = 10.0 * torch.tanh(logits + self.step_bias_weight * (dyn_cost / 10.0))
                logits = logits.masked_fill(invalid, -1e4)
                if done.any():
                    logits[done] = -1e4
                    logits[done, 0] = 0.0
                action = logits.argmax(dim=-1)

            d_km = dist_k[batch_idx, cur_node, action]
            h_up = uphill_k[batch_idx, cur_node, action]
            tons_now = (truck_mass + used_cap * capacity) / 1000.0
            dispatch = torch.where(cur_node == 0, torch.full_like(d_km, trip_penalty), torch.zeros_like(d_km))
            step_cost = alpha * d_km + beta * tons_now * (h_up / 100.0) + dispatch
            total_cost += torch.where(~done, step_cost, torch.zeros_like(step_cost))

            picked = demand_k[batch_idx, action]
            used_cap = torch.where(action == 0, torch.zeros_like(used_cap), used_cap + picked)
            visited[batch_idx, action] = True
            cur_node = action
            routes.append(cur_node)

        routes = torch.stack(routes, dim=1)
        best_idx = total_cost.argmin().item()
        return routes[best_idx].cpu().tolist()


# ==============================================================================
# 2. REGIONAL DIGITAL TWIN LOADER / BUILDER
# ==============================================================================
@st.cache_resource
def load_policy():
    policy = UniversalHillRoutingPolicy(embed_dim=128, num_layers=3, num_heads=8).to(DEVICE)
    policy.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    policy.eval()
    return policy


def fetch_srtm_elevations(G, batch_size=100, pause=1.05):
    nodes = list(G.nodes(data=True))
    elev_dict = {}
    total_batches = math.ceil(len(nodes) / batch_size)
    prog = st.progress(0.0, text=f"Fetching 30m SRTM elevations ({len(nodes)} nodes)...")
    for b in range(total_batches):
        chunk = nodes[b * batch_size : (b + 1) * batch_size]
        loc_str = "|".join(f"{d['y']:.6f},{d['x']:.6f}" for _, d in chunk)
        url = f"https://api.opentopodata.org/v1/srtm30m?locations={loc_str}"
        try:
            resp = requests.get(url, timeout=20).json()
            for (nid, _), res in zip(chunk, resp.get("results", [])):
                val = res.get("elevation")
                elev_dict[nid] = float(val) if val is not None else 1200.0
        except Exception:
            for nid, _ in chunk:
                elev_dict[nid] = 1200.0
        prog.progress((b + 1) / total_batches)
        if b < total_batches - 1:
            time.sleep(pause)
    prog.empty()
    nx.set_node_attributes(G, elev_dict, name="elevation")
    return G


@st.cache_resource
def load_or_build_region(slug, lat, lon, radius_m, n_wards=20):
    graph_path = f"data/{slug}_road_network.graphml"
    matrix_path = f"data/multi_town/{slug}_matrices.npz"

    if os.path.exists(graph_path) and os.path.exists(matrix_path):
        G = ox.load_graphml(graph_path)
        return G, dict(np.load(matrix_path))

    with st.spinner(f"Building digital twin for {slug.replace('_', ' ').title()} (cached after first run)..."):
        if os.path.exists(graph_path):
            G = ox.load_graphml(graph_path)
        else:
            G = ox.graph_from_point((lat, lon), dist=radius_m, network_type="drive", simplify=True)
            largest_scc = max(nx.strongly_connected_components(G), key=len)
            G = G.subgraph(largest_scc).copy()
            G = fetch_srtm_elevations(G)
            G = ox.elevation.add_edge_grades(G, add_absolute=True)

        for u, v, k, d in G.edges(keys=True, data=True):
            eu = float(G.nodes[u].get("elevation", 1200.0))
            ev = float(G.nodes[v].get("elevation", 1200.0))
            d["uphill_m"] = max(0.0, ev - eu)
            d["downhill_m"] = max(0.0, eu - ev)

        ox.save_graphml(G, graph_path)

        nodes_gdf = ox.graph_to_gdfs(G, edges=False)
        coords = nodes_gdf[["y", "x"]].to_numpy()
        elevs = nodes_gdf["elevation"].to_numpy()

        # 15th percentile elevation depot (realistic municipal boundary yard)
        depot_idx = int(np.argmin(np.abs(elevs - np.percentile(elevs, 15))))
        depot_osm_id = int(nodes_gdf.index[depot_idx])

        k_clusters = min(n_wards, max(5, len(coords) - 1))
        kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10).fit(coords)
        ward_osm_ids = [
            int(ox.distance.nearest_nodes(G, X=float(w_lon), Y=float(w_lat)))
            for w_lat, w_lon in kmeans.cluster_centers_
        ]

        all_node_ids = [depot_osm_id] + ward_osm_ids
        M = len(all_node_ids)
        dist_matrix = np.zeros((M, M), dtype=np.float32)
        uphill_matrix = np.zeros((M, M), dtype=np.float32)
        downhill_matrix = np.zeros((M, M), dtype=np.float32)
        node_elevations = np.array([float(G.nodes[nid]["elevation"]) for nid in all_node_ids], dtype=np.float32)
        node_coords = np.array([[float(G.nodes[nid]["y"]), float(G.nodes[nid]["x"])] for nid in all_node_ids], dtype=np.float32)

        for i, src in enumerate(all_node_ids):
            lengths, paths = nx.single_source_dijkstra(G, src, weight="length")
            for j, dst in enumerate(all_node_ids):
                if i == j or dst not in paths:
                    continue
                path = paths[dst]
                dist_matrix[i, j] = lengths[dst] / 1000.0
                up, down = 0.0, 0.0
                for u, v in zip(path[:-1], path[1:]):
                    ed = min(G[u][v].values(), key=lambda d: d["length"])
                    up += float(ed["uphill_m"])
                    down += float(ed["downhill_m"])
                uphill_matrix[i, j] = up
                downhill_matrix[i, j] = down

        np.savez(
            matrix_path,
            dist_matrix=dist_matrix,
            uphill_matrix=uphill_matrix,
            downhill_matrix=downhill_matrix,
            node_elevations=node_elevations,
            node_coords=node_coords,
            osm_ids=np.array(all_node_ids),
        )
        return G, dict(np.load(matrix_path))


# ==============================================================================
# 3. PHYSICS EVALUATOR, OR-TOOLS & MAP HELPERS
# ==============================================================================
def evaluate_route_trace(route, dist_mat, uphill_mat, demand_kg, elevs, truck_mass, alpha, beta):
    clean = [route[0]] + [n for i, n in enumerate(route[1:]) if n != route[i]]
    total_cost, total_dist, uphill_ton_m = 0.0, 0.0, 0.0
    cur_load = 0.0
    elev_trace = [float(elevs[clean[0]])]
    load_trace = [0.0]
    trips = []
    cur_trip = [0]

    for u, v in zip(clean[:-1], clean[1:]):
        d_km = float(dist_mat[u, v])
        h_up = float(uphill_mat[u, v])
        total_tons = (truck_mass + cur_load) / 1000.0
        total_cost += alpha * d_km + beta * total_tons * (h_up / 100.0)
        total_dist += d_km
        uphill_ton_m += (cur_load / 1000.0) * h_up

        if v == 0:
            cur_trip.append(0)
            trips.append((cur_trip, cur_load))
            cur_trip = [0]
            cur_load = 0.0
        else:
            cur_trip.append(v)
            cur_load += float(demand_kg[v])

        elev_trace.append(float(elevs[v]))
        load_trace.append(cur_load)

    return {
        "cost": total_cost,
        "dist": total_dist,
        "uphill_ton_m": uphill_ton_m,
        "elev_trace": elev_trace,
        "load_trace": load_trace,
        "clean_route": clean,
        "trips": trips,
    }


def solve_ortools_flat(dist_mat_km, demand_kg, capacity_kg, num_vehicles=8):
    M = len(demand_kg)
    dist_int = (dist_mat_km * 1000).astype(int)
    demands_int = [int(round(d)) for d in demand_kg]
    cap_int = int(round(capacity_kg))

    manager = pywrapcp.RoutingIndexManager(M, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)
    transit_cb = routing.RegisterTransitCallback(
        lambda i, j: int(dist_int[manager.IndexToNode(i)][manager.IndexToNode(j)])
    )
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb)
    demand_cb = routing.RegisterUnaryTransitCallback(lambda i: demands_int[manager.IndexToNode(i)])
    routing.AddDimensionWithVehicleCapacity(demand_cb, 0, [cap_int] * num_vehicles, True, "Capacity")

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(400)

    solution = routing.SolveWithParameters(params)
    if not solution:
        return [0]

    full_route = [0]
    for v in range(num_vehicles):
        idx, trip = routing.Start(v), []
        while not routing.IsEnd(idx):
            trip.append(manager.IndexToNode(idx))
            idx = solution.Value(routing.NextVar(idx))
        trip.append(0)
        if len(trip) > 2:
            full_route.extend(trip[1:])
    return full_route


def expand_route_to_latlon(G, ward_seq, osm_ids):
    coords_path = []
    clean_seq = [ward_seq[0]] + [n for i, n in enumerate(ward_seq[1:]) if n != ward_seq[i]]
    for u_idx, v_idx in zip(clean_seq[:-1], clean_seq[1:]):
        try:
            sp = nx.shortest_path(G, osm_ids[u_idx], osm_ids[v_idx], weight="length")
            for u, v in zip(sp[:-1], sp[1:]):
                edge_data = min(G[u][v].values(), key=lambda d: d["length"])
                if "geometry" in edge_data:
                    coords_path.extend((lat, lon) for lon, lat in edge_data["geometry"].coords)
                else:
                    coords_path.append((G.nodes[u]["y"], G.nodes[u]["x"]))
                    coords_path.append((G.nodes[v]["y"], G.nodes[v]["x"]))
        except nx.NetworkXNoPath:
            pass
    return coords_path


def add_numbered_stops(fg, route, coords, elevs, demands, badge_color, text_color="#0f172a"):
    stop_num, trip_num, seen = 1, 1, set()
    for idx in route[1:]:
        if idx == 0:
            trip_num += 1
            continue
        if idx in seen:
            continue
        seen.add(idx)
        lat, lon = coords[idx]
        html = f"""<div style="background:{badge_color};color:{text_color};border:2px solid #fff;
            border-radius:50%;width:22px;height:22px;line-height:18px;text-align:center;
            font-size:11px;font-weight:700;box-shadow:0 1px 4px rgba(0,0,0,0.6);">{stop_num}</div>"""
        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(html=html, icon_size=(22, 22), icon_anchor=(11, 11)),
            popup=f"<b>Stop #{stop_num}</b> (Trip {trip_num})<br>Ward {idx}<br>Elev: {elevs[idx]:.0f} m<br>Waste: {demands[idx]:.0f} kg",
        ).add_to(fg)
        stop_num += 1


# ==============================================================================
# 4. STREAMLIT UI & SIDEBAR CONTROLS
# ==============================================================================
st.title("Universal Mountain Waste Routing — Multi-Town DRL Simulator")

policy = load_policy()

with st.sidebar:
    st.header("1. Region Selection")
    region_choice = st.selectbox(
        "Target Hill Town / Corridor",
        list(SIKKIM_REGIONS.keys()) + ["Custom Coordinates (Any Hill Town)"],
    )

    if region_choice == "Custom Coordinates (Any Hill Town)":
        custom_lat = st.number_input("Latitude", value=27.1328, format="%.4f")
        custom_lon = st.number_input("Longitude", value=88.2833, format="%.4f")
        custom_rad = st.slider("Road Radius (m)", 3000, 7000, 4500, 500)
        region_slug = f"custom_{custom_lat:.3f}_{custom_lon:.3f}".replace(".", "_")
        center_coords = (custom_lat, custom_lon)
        radius_m = custom_rad
        region_note = "Zero-shot spatial generalization test on custom coordinates."
    else:
        reg = SIKKIM_REGIONS[region_choice]
        region_slug = reg["slug"]
        center_coords = reg["coords"]
        radius_m = reg["radius"]
        region_note = reg["notes"]

    st.header("2. Scenario Preset")
    preset = st.selectbox(
        "Operational Condition",
        [
            "Normal Day",
            "Peak Tourism Season (Festivals / Summer)",
            "Monsoon Landslide Disruption",
            "Extreme Stress Test (Tourism + Landslides)",
        ],
    )

    defaults = {
        "Normal Day": (1.0, 0, 1.5, 1500),
        "Peak Tourism Season (Festivals / Summer)": (2.1, 0, 1.5, 1500),
        "Monsoon Landslide Disruption": (1.1, 4, 2.0, 1500),
        "Extreme Stress Test (Tourism + Landslides)": (2.2, 5, 2.2, 1300),
    }
    def_surge, def_blocks, def_beta, def_cap = defaults[preset]

    day_seed = st.number_input("Simulated Day (Random Seed)", min_value=1, max_value=999, value=42)
    tourism_mult = st.slider("Tourism Waste Surge (Top 7 Wards)", 1.0, 2.5, float(def_surge), 0.1)
    num_landslides = st.slider("Monsoon Blocked Corridors", 0, 10, int(def_blocks), 1)
    detour_penalty = st.slider("Landslide Detour Multiplier", 2.0, 5.0, 3.0, 0.5)

    st.header("3. Hill-Truck Physics")
    truck_cap = st.slider("Truck Waste Capacity (kg)", 1000, 2500, int(def_cap), 100)
    truck_mass = st.slider("Empty Truck Mass (kg)", 2000, 3500, 2500, 100)
    beta = st.slider("Uphill Fuel Penalty (beta)", 0.0, 3.0, float(def_beta), 0.1)
    alpha = 1.0

    run_ortools = st.checkbox("Benchmark vs. Flat OR-Tools", value=True)
    map_style = st.radio("Base Map", ["Satellite (Esri)", "Street Map (OSM)"], horizontal=True)

G, data = load_or_build_region(region_slug, center_coords[0], center_coords[1], radius_m)
base_dist = data["dist_matrix"]
base_uphill = data["uphill_matrix"]
base_downhill = data.get("downhill_matrix", base_uphill.T)
elevs = data["node_elevations"]
coords = data["node_coords"]
osm_ids = data["osm_ids"].tolist()
M = len(osm_ids)
top_tourist_wards = (np.argsort(elevs[1:])[::-1][: min(7, M - 1)] + 1).tolist()

st.info(
    f"**Active Region:** {region_choice}  |  "
    f"**Depot Elevation (15th pct):** {elevs[0]:.0f}m  |  **Upper Ridge:** {elevs.max():.0f}m  \n{region_note}"
)

# ==============================================================================
# 5. RUN SIMULATION & SOLVERS
# ==============================================================================
rng = np.random.default_rng(day_seed)
demand_kg = rng.uniform(100.0, 260.0, size=M).astype(np.float32)
demand_kg[0] = 0.0
for w in top_tourist_wards:
    demand_kg[w] = min(demand_kg[w] * tourism_mult, truck_cap * 0.65)

dist_mat = base_dist.copy()
uphill_mat = base_uphill.copy()
downhill_mat = base_downhill.copy()
blocked_pairs = []
if num_landslides > 0:
    for _ in range(num_landslides):
        u, v = int(rng.integers(1, M)), int(rng.integers(1, M))
        if u != v:
            dist_mat[u, v] *= detour_penalty
            blocked_pairs.append((u, v))

rel = coords - coords[0:1]
rel_xy = rel / (np.abs(rel).max() + 1e-6)
e_min, e_max = elevs.min(), elevs.max()
e_norm = (elevs - e_min) / (e_max - e_min + 1e-6)
e_above = (elevs - elevs[0]) / (e_max - e_min + 1e-6)

batch = {
    "demand_norm": torch.tensor(demand_kg / truck_cap, dtype=torch.float32, device=DEVICE).unsqueeze(0),
    "dist": torch.tensor(dist_mat, dtype=torch.float32, device=DEVICE).unsqueeze(0),
    "uphill": torch.tensor(uphill_mat, dtype=torch.float32, device=DEVICE).unsqueeze(0),
    "downhill": torch.tensor(downhill_mat, dtype=torch.float32, device=DEVICE).unsqueeze(0),
    "rel_xy": torch.tensor(rel_xy, dtype=torch.float32, device=DEVICE).unsqueeze(0),
    "elev_norm": torch.tensor(e_norm, dtype=torch.float32, device=DEVICE).unsqueeze(0),
    "elev_above_depot": torch.tensor(e_above, dtype=torch.float32, device=DEVICE).unsqueeze(0),
}

t0 = time.perf_counter()
drl_route = policy.solve(batch, truck_mass, truck_cap, alpha, beta, trip_penalty=2.0, pomo_starts=10)
drl_ms = (time.perf_counter() - t0) * 1000.0
drl_res = evaluate_route_trace(drl_route, dist_mat, uphill_mat, demand_kg, elevs, truck_mass, alpha, beta)

ort_res, ort_ms = None, None
if run_ortools:
    t0 = time.perf_counter()
    ort_route = solve_ortools_flat(dist_mat, demand_kg, truck_cap)
    ort_ms = (time.perf_counter() - t0) * 1000.0
    ort_res = evaluate_route_trace(ort_route, dist_mat, uphill_mat, demand_kg, elevs, truck_mass, alpha, beta)

# ==============================================================================
# 6. KPI CARDS
# ==============================================================================
c1, c2, c3, c4 = st.columns(4)
if ort_res:
    e_delta = (1.0 - drl_res["cost"] / ort_res["cost"]) * 100.0
    u_delta = (1.0 - drl_res["uphill_ton_m"] / max(ort_res["uphill_ton_m"], 1e-6)) * 100.0
    d_delta = drl_res["dist"] - ort_res["dist"]
    c1.metric("Physics Energy Index (DRL)", f"{drl_res['cost']:.1f}", f"{e_delta:+.1f}% saved vs OR-Tools")
    c2.metric("Loaded Uphill Work", f"{drl_res['uphill_ton_m']:.0f} ton-m", f"{u_delta:+.1f}% reduced")
    c3.metric("Total Road Distance", f"{drl_res['dist']:.1f} km", f"{d_delta:+.1f} km vs OR-Tools", delta_color="inverse")
    c4.metric("Rerouting Speed", f"{drl_ms:.1f} ms", f"{ort_ms / max(drl_ms, 0.1):.0f}x faster than OR-Tools")
else:
    c1.metric("Physics Energy Index (DRL)", f"{drl_res['cost']:.1f}")
    c2.metric("Loaded Uphill Work", f"{drl_res['uphill_ton_m']:.0f} ton-m")
    c3.metric("Total Road Distance", f"{drl_res['dist']:.1f} km")
    c4.metric("Rerouting Speed", f"{drl_ms:.1f} ms")

# ==============================================================================
# 7. INTERACTIVE MAP + ELEVATION/CARGO PROFILE
# ==============================================================================
col_map, col_chart = st.columns([1.35, 1.0])

with col_map:
    st.subheader(f"Live Route Map — {region_slug.replace('_', ' ').title()}")
    m = folium.Map(location=center_coords, zoom_start=13, tiles=None)

    if map_style == "Satellite (Esri)":
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery", name="Satellite", overlay=False
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
            attr="Esri Labels", name="Labels", overlay=True
        ).add_to(m)
    else:
        folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)

    folium.Marker(
        coords[0],
        popup=f"<b>DEPOT (Municipal Boundary)</b><br>Elev: {elevs[0]:.0f} m",
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
    ).add_to(m)

    fg_drl = folium.FeatureGroup(name="Universal Elevation DRL (Cyan)", show=True)
    folium.PolyLine(
        expand_route_to_latlon(G, drl_res["clean_route"], osm_ids),
        color="#00f5d4", weight=4.5, opacity=0.95
    ).add_to(fg_drl)
    add_numbered_stops(fg_drl, drl_res["clean_route"], coords, elevs, demand_kg, "#00f5d4")
    fg_drl.add_to(m)

    if ort_res:
        fg_ort = folium.FeatureGroup(name="Flat OR-Tools (Coral)", show=False)
        folium.PolyLine(
            expand_route_to_latlon(G, ort_res["clean_route"], osm_ids),
            color="#ff4d6d", weight=4.0, opacity=0.85, dash_array="8, 6"
        ).add_to(fg_ort)
        add_numbered_stops(fg_ort, ort_res["clean_route"], coords, elevs, demand_kg, "#ff4d6d", "#ffffff")
        fg_ort.add_to(m)

    if blocked_pairs:
        fg_blk = folium.FeatureGroup(name="Simulated Landslide Detours (Yellow)", show=True)
        for u, v in blocked_pairs:
            mid_lat = (coords[u][0] + coords[v][0]) / 2
            mid_lon = (coords[u][1] + coords[v][1]) / 2
            folium.Marker(
                [mid_lat, mid_lon],
                icon=folium.Icon(color="orange", icon="exclamation-triangle", prefix="fa"),
                popup=f"<b>Landslide Detour ({detour_penalty}x)</b><br>Ward {u} -> Ward {v}",
            ).add_to(fg_blk)
        fg_blk.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, width=None, height=520, returned_objects=[])

with col_chart:
    st.subheader("Elevation vs. Truck Cargo Profile")
    fig, ax1 = plt.subplots(figsize=(6, 4.2))
    steps = range(len(drl_res["elev_trace"]))
    ax1.plot(steps, drl_res["elev_trace"], color="#0f766e", linewidth=2.2, label="DRL Elevation (m)")
    ax1.fill_between(steps, elevs.min(), drl_res["elev_trace"], color="#0f766e", alpha=0.12)
    ax1.set_xlabel("Route Stop Sequence")
    ax1.set_ylabel("Elevation (m)", color="#0f766e")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.bar(steps, drl_res["load_trace"], color="#f59e0b", alpha=0.45, width=0.55, label="DRL Cargo Load (kg)")
    ax2.set_ylabel("Cargo Weight (kg)", color="#b45309")
    ax2.set_ylim(0, truck_cap * 1.15)
    ax1.set_title("Universal DRL: Climbs Light, Fills Up Downhill")
    st.pyplot(fig)

    st.subheader("DRL Trip-by-Trip Schedule")
    trip_rows = []
    for t_idx, (seq, load_kg) in enumerate(drl_res["trips"], 1):
        ward_list = [w for w in seq if w != 0]
        start_elev = elevs[ward_list[0]] if ward_list else elevs[0]
        end_elev = elevs[ward_list[-1]] if ward_list else elevs[0]
        trip_rows.append({
            "Trip": f"Trip {t_idx}",
            "Ward Sequence": " -> ".join(str(w) for w in seq),
            "First -> Last Elev": f"{start_elev:.0f}m -> {end_elev:.0f}m",
            "Waste Collected": f"{load_kg:.0f} kg",
        })
    st.dataframe(pd.DataFrame(trip_rows), use_container_width=True, hide_index=True)