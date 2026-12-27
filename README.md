# Sikkim Adaptive Waste Routing & Tourism Load Balancing (Universal Hill DRL)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20AMP-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/GUI-Streamlit%20%2B%20Folium-FF4B4B?logo=streamlit&logoColor=white)
![OSMnx](https://img.shields.io/badge/Geospatial-OSMnx%20%2B%20SRTM%2030m-0F766E)
![OR-Tools](https://img.shields.io/badge/Baseline-Google%20OR--Tools-4285F4)

A **Physics-Informed Deep Reinforcement Learning (DRL)** system designed to solve municipal solid waste collection and tourism load balancing across steep Himalayan hill towns—including **Gangtok, Namchi, Gyalshing–Pelling, Mangan, Kalimpong, Kurseong, and Singtam**.

By fusing real OpenStreetMap road networks with 30-meter NASA SRTM elevation profiles, the system trains a single **Universal Hill Routing Policy** (Edge-Biased Graph Attention Transformer + POMO multi-start decoder) that autonomously discovers gravity-assisted **"climb empty, sweep downhill"** routes and reroutes around monsoon landslides in milliseconds.

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Key Results & Benchmarks](#2-key-results--benchmarks)
3. [System Architecture](#3-system-architecture)
4. [Data Stack & Digital Twins](#4-data-stack--digital-twins)
5. [Physics-Informed Cost Formulation](#5-physics-informed-cost-formulation)
6. [Model & Training Methodology](#6-model--training-methodology)
7. [Repository Structure](#7-repository-structure)
8. [Installation & Quick Start](#8-installation--quick-start)
9. [Running the Interactive Simulator](#9-running-the-interactive-simulator)
10. [Reproducing Data & Training](#10-reproducing-data--training)
11. [Future Enhancements](#11-future-enhancements)

---

## 1. Problem Statement

Conventional vehicle routing solvers (e.g., Google OR-Tools configured for flat-city road distance) assume that traveling $A \to B$ costs the same as $B \to A$ and ignore how vehicle payload affects fuel burn on steep gradients. In Eastern Himalayan municipalities, these assumptions break down across four critical dimensions:

* **Extreme Vertical Gradients & Asymmetric Costs:** Hill towns span **700 m to 1,300+ m** of elevation change within a 4–5 km radius, connected by hairpin switchbacks and one-way arterial loops (e.g., NH-10, NH-310, SH-2). Climbing uphill is strictly more expensive than descending ($\text{Cost}(A \to B) \neq \text{Cost}(B \to A)$).
* **Load-Dependent Fuel Burn:** A municipal tipper truck (`~2,500 kg` empty) hauling `1,500–2,500 kg` of waste uphill multiplies gravitational work, diesel consumption, and mechanical wear.
* **Seasonal Tourism Surges:** Peak festival and holiday seasons cause waste in high-elevation commercial hubs (e.g., MG Marg in Gangtok, Pelling ridge) to spike by **$1.5\times\text{–}2.3\times$**, overflowing static routes.
* **Monsoon Landslide Disruptions:** Sudden slope failures and single-lane chokepoints require sub-second rerouting—far faster than classical metaheuristics can re-solve.

---

## 2. Key Results & Benchmarks

Evaluated against **Google OR-Tools** (Guided Local Search flat-distance baseline) across unseen peak-tourism and monsoon-landslide stress-test days:

| Metric | Flat OR-Tools | Elevation-Aware DRL | Impact |
| :--- | :---: | :---: | :--- |
| **Loaded Uphill Work (ton-m)** | `1,696.3 ton-m` | `803.0 ton-m` | **-52.7% reduction** in heavy uphill hauling |
| **Rerouting Latency (ms/day)** | `530.1 ms` | `14.39 ms` | **~36.8× faster** real-time landslide rerouting |
| **Composite Physics Energy Index** | `372.66` | `363.88` | **+2.36% net saved** (including fixed empty chassis lift) |
| **Total Road Distance (km)** | `167.71 km` | `170.10 km` | `+1.4%` strategic detour to avoid loaded climbs |

* **Multi-Town Curriculum Convergence:** Across 6 real Himalayan towns (`Gangtok`, `Namchi`, `Gyalshing–Pelling`, `Mangan`, `Kalimpong`, `Kurseong`) plus 20 procedural multi-ridge synthetic terrains, validation energy dropped from **`465.33` → `425.92`** with clean multi-trip bin packing (eliminating single-ward orphan trips).

---

## 3. System Architecture

```text
OpenStreetMap (OSMnx) + NASA SRTM 30m DEM
                  │
                  ▼
  Strongly Connected 3D Road Graph (.graphml)
  + 21×21 Asymmetric Matrices (.npz: dist, uphill, downhill)
                  │
                  ▼
  MultiTownCurriculumEnv (6 Real Towns + 20 Synthetic Terrains)
  Dynamic Tourism Surges | Monsoon Detours | Fleet Physics
                  │
                  ▼
  UniversalHillRoutingPolicy (PyTorch + FP16 AMP)
  ├── 3-Channel Edge-Biased Graph Attention Encoder (MatNet-style)
  └── Autoregressive Capacity-Masked POMO Pointer Decoder (K=10)
                  │
                  ▼
  Streamlit + Folium Satellite Decision-Support GUI (app.py)
```

---

## 4. Data Stack & Digital Twins

Every town is converted into a lightweight, cached digital twin for $O(1)$ GPU tensor indexing:

* **Road Network Topology (`OSMnx` & `NetworkX`):** Extracts drivable roads (`network_type="drive"`) and prunes them to the **largest Strongly Connected Component (SCC)** to guarantee every ward is reachable and returnable along one-way mountain loops.
* **30m Elevation Fusion:** Tags every road intersection with SRTM altitude data via the **Open Topo Data API** (with offline `rasterio` GeoTIFF support when a local `.tif` DEM is provided). Computes directional climb `uphill_m = max(0, elev_v - elev_u)` and descent `downhill_m = max(0, elev_u - elev_v)`.
* **Ward Clustering & Depot Placement:** Aggregates street intersections into **20 collection wards** via K-Means clustering. The transfer depot (**Node 0**) is placed at the **15th-percentile elevation** to mirror realistic municipal yards along lower valley-edge highways (avoiding inaccessible river gorges).
* **Asymmetric Matrix Schema (`<town>_matrices.npz`):**

| Array Key | Shape | Dtype | Unit | Description |
| :--- | :---: | :---: | :---: | :--- |
| `dist_matrix` | `(21, 21)` | `float32` | km | Shortest-path drivable road distance $i \to j$ |
| `uphill_matrix` | `(21, 21)` | `float32` | m | Cumulative positive climb along path $i \to j$ |
| `downhill_matrix` | `(21, 21)` | `float32` | m | Cumulative elevation drop along path $i \to j$ |
| `node_elevations` | `(21,)` | `float32` | m ASL | 30m SRTM altitude of depot and ward centroids |
| `node_coords` | `(21, 2)` | `float32` | deg | WGS84 `[latitude, longitude]` coordinates |
| `osm_ids` | `(21,)` | `int64` | ID | OSM intersection IDs for curved street rendering |

---

## 5. Physics-Informed Cost Formulation

At step $t$, when a truck with empty chassis mass $M_{\text{empty}}$ and current accumulated cargo load $L_t$ drives from ward $i$ to ward $j$, the step energy and dispatch cost is:

$$\text{Cost}(i \to j \mid L_t) = \alpha \cdot D[i, j] + \beta \cdot \left(\frac{M_{\text{empty}} + L_t}{1000}\right) \cdot \left(\frac{H_{\text{up}}[i, j]}{100}\right) + \lambda_{\text{trip}} \cdot \mathbb{I}(i = 0)$$

* $\alpha \cdot D[i, j]$ — Baseline rolling resistance and road-distance fuel consumption.
* $\beta \cdot \text{Total\_Tons} \cdot (H_{\text{up}} / 100)$ — Load-dependent gravitational energy penalty for climbing uphill while heavy.
* $\lambda_{\text{trip}} \cdot \mathbb{I}(i = 0)$ — Fixed depot dispatch penalty encouraging tight capacity bin-packing and eliminating single-ward orphan trips.

---

## 6. Model & Training Methodology

* **3-Channel Edge-Biased Attention Encoder:** Injects normalized `[distance, uphill, downhill]` directly into multi-head self-attention logits so every node embedding captures directional switchbacks and slopes.
* **Scale-Invariant Relative Features:** Uses depot-centered offsets `(dx, dy)` $\in [-1, 1]$, normalized town elevation `[0, 1]`, and signed height above the depot—allowing zero-shot transfer to unseen towns at completely different altitudes (e.g., Singtam at `~426 m` vs. Pelling at `~2,150 m`).
* **Autoregressive Pointer Decoder with Hard Masking:** Enforces strict vehicle payload limits via `-1e4` logit masking and incorporates a dynamic gravitational lookahead bias based on instantaneous cargo mass.
* **POMO + REINFORCE:** Launches $K = 10$ parallel rollouts per simulated day starting from different high-elevation ridge wards. Using the mean reward across those $K$ starts as a self-baseline eliminates the need for a separate critic network and stabilizes gradients:
  $$A_k = R(\tau_k) - \frac{1}{K}\sum_{j=1}^{K} R(\tau_j), \qquad \mathcal{L}(\theta) = -\mathbb{E}\left[A_k \sum_{t} \log \pi_\theta(a_t \mid s_t)\right]$$
* **Training Efficiency:** Trained with **PyTorch FP16 Automatic Mixed Precision (`torch.amp`)**, `AdamW`, Cosine Annealing LR decay, and gradient norm clipping (`max_norm=1.0`).

---

## 7. Repository Structure

```text
sikkim-hill-waste-routing-drl/
├── app.py                               # Interactive Streamlit + Folium multi-town simulator
├── build_universal_data.py              # OSMnx + SRTM downloader & synthetic ridge generator
├── train_universal_agent.py             # 26-environment POMO curriculum training script
├── checkpoints/
│   └── best_universal_hill_drl.pt       # Trained Universal Hill Routing Policy weights
├── data/
│   ├── gangtok_road_network.graphml     # Cached street graph (plus other towns)
│   └── multi_town/
│       └── *_matrices.npz               # Precomputed asymmetric 21×21 matrices
├── *.ipynb                              # Development, training & evaluation notebooks
├── requirements.txt                     # Python dependencies
├── .gitignore
└── README.md
```

---

## 8. Installation & Quick Start

Clone the repository and install dependencies inside a virtual environment (using `uv` or standard `pip`):

```bash
git clone https://github.com/Swapnil-Chettri/sikkim-hill-waste-routing-drl.git
cd sikkim-hill-waste-routing-drl

# Option A: Using uv (recommended)
uv venv
.venv\Scripts\activate      # Windows (PowerShell)
uv pip install -r requirements.txt

# Option B: Standard pip
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

> **GPU Note (Windows):** By default PyPI installs CPU-only PyTorch. If you have an NVIDIA GPU, install the CUDA-enabled wheel first:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
> ```

---

## 9. Running the Interactive Simulator

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

### Simulator Features
* **Regional Switcher:** Test **Gangtok, Namchi, Gyalshing–Pelling, Mangan, Kalimpong, Singtam**, or enter custom GPS coordinates for any hilly region.
* **Scenario Presets:** One-click presets for *Normal Day*, *Peak Tourism Season*, *Monsoon Landslide Disruption*, and *Extreme Stress Test*.
* **Physics Controls:** Adjust truck capacity (`kg`), empty chassis mass (`kg`), uphill fuel penalty ($\beta$), and landslide detour multipliers live.
* **Satellite Visualization:** Toggleable **Esri World Imagery** and **OpenStreetMap** layers with curved street polylines, numbered stop badges (`1, 2, 3...`), and landslide warning markers.
* **Diagnostics:** Real-time KPI cards vs. Google OR-Tools, an **Elevation vs. Truck Cargo Profile** chart, and a trip-by-trip schedule table.

---

## 10. Reproducing Data & Training

To rebuild the 26-environment dataset (6 real Himalayan towns + 20 procedural terrains) and retrain the universal policy from scratch:

```bash
# 1. Build real & synthetic mountain digital twins
python build_universal_data.py

# 2. Train the universal Edge-Biased Transformer + POMO policy
python train_universal_agent.py
```

The best multi-town validation checkpoint is automatically saved to `checkpoints/best_universal_hill_drl.pt`.

---

## 11. Future Enhancements

* **2-Opt Local Search Post-Processing:** Lightweight intra-trip polish on top of the DRL output for further energy savings in saddle-ridge towns.
* **Live Weather & Landslide Feeds:** Integrating real-time IMD rainfall alerts and Sikkim traffic advisories into the corridor blockage matrix.
* **Multi-Depot & Heterogeneous Fleet Support:** Scaling to mixed fleets (small 4×4 ridge pickups + large valley compactors) across municipal transfer yards.
* **20-Start Inference Sweeps (`K = M - 1`):** Evaluating every ward as a candidate POMO start during live dispatch for tighter route optimality in under 25 ms.

---

## License & Acknowledgments
Built with open geospatial data from **OpenStreetMap** (`OSMnx`), **NASA SRTM 30m** elevation models (via Open Topo Data), **PyTorch**, **Google OR-Tools**, **Folium**, and **Streamlit**.