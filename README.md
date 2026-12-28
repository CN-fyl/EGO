# EGO: Spatial Conflict-Aware Signed Graph Partitioning for 3D Neuron Segmentation

Official C++17 and Python implementation of **Evidence-Gated Optimization (EGO)** from:

> **Spatial Conflict-Aware Signed Graph Partitioning for 3D Neuron Segmentation**  
> Yulong Fan, Peipei Li  
> *Key Laboratory of Knowledge Engineering with Big Data (Ministry of Education), Hefei University of Technology*  
> *Center for Big Data and Population Health of IHM, Anhui Medical University*

---

## Overview

In 3D electron microscopy (EM) neuron superpixel agglomeration, distinct interfaces can carry identical net linear cut weight while representing either contiguous segments of one neurite or two separate neurites divided by a localized membrane patch. EGO is a **training-free, single-core CPU signed-graph partitioning solver** designed to separate equal-net-weight interfaces without global threshold tuning:

1. **Local 3D-Box Conflict Regularization (LBCR)**: Preserves area-calibrated linear cut weights $w_e = (a_e / a_{\mathrm{ref}})\ln((1 - q_e)/q_e)$ while aggregating local $4 \times 32 \times 32$-voxel box volume support $w^+_{C,b}$ and internal repulsive evidence $w^-_{C,b}$ (raw negative edges plus tangential sheet membrane residuals $r_e$) through the jointly non-convex smooth conflict kernel $\psi_{r_0^{\mathrm{eff}}}(w^+, w^-) = \rho^2 / (\rho + r_0^{\mathrm{eff}})$ (where $\rho = w^+ w^- / (w^+ + w^-)$) and volume negative-entropy regularizer $\beta_{\mathrm{eff}} \sum_C V_C \ln V_C$.
2. **Sign-Preserving Deterministic Multi-Round Contraction (DMRC, Algorithm 1)**: Performs deterministic multi-round mutual positive-edge matching on bounded signed surrogate weights while preserving non-positive quotient interfaces, then rebuilds the initial partition on the original graph with 16-bin boundary histogram tail filtering.
3. **Conflict-Gated Merging & Local QPBO Refinement**: Maintains an area-normalized lazy max-heap and triggers bidirectional local QPBO / Dinic roof-dual boundary transfers and independent splits on high-conflict interfaces ($w^-_{AB} + \Delta\mathcal{E}_{\mathrm{conf}} \ge 12.5$), verified strictly against the exact full 3D-box energy.
4. **Two-Pass Bounded-Budget Auditing (BBA, Algorithm 2)** & **External Plug-in Mode**: Inspects residual high-conflict clusters in descending $(\Phi, W)$ order before and after merging within a per-pass edge cap ($B_E = 200{,}000$). Single-pass BBA can also be applied directly as a low-overhead false-merge auditing plug-in to partitions produced by external solvers.
5. **Streaming Chunked 3D RAG Builder**: Builds exact block-interior and cross-block face-seam region adjacency graphs for multi-billion-voxel EM volumes at low host memory.

---

## Repository Structure

```text
.
├── Makefile                            # Zero-dependency C++17 build (g++ + make, no CUDA required)
├── LICENSE                             # MIT License
├── requirements.txt                    # Python dependencies (numpy; scipy optional)
├── configs/
│   ├── ego_default.json                # Fixed default parameters (Supplement Table S1)
│   └── ego_ablations.json              # EGO component & parameter ablation presets (Table 5, Supplement Tables S2-S4)
├── cpp/
│   ├── ego_core.cpp                    # Pure-CPU C++17 EGO solver, exact energy evaluator, monolithic RAG builder
│   ├── dmrc_cpu.hpp                    # DMRC (Algorithm 1) header
│   ├── dmrc_cpu.cpp                    # DMRC (Algorithm 1) deterministic CPU implementation
│   ├── stream_rag.cpp                  # Streaming chunked interior + face-seam 3D RAG builder
│   └── tests/
│       └── test_dmrc_cpu.cpp           # Standalone C++17 unit tests for DMRC
├── ego/
│   ├── __init__.py
│   ├── solver.py                       # Python ctypes interface (RAG builder, EGO solver, energy, BBA plug-in)
│   ├── streaming_rag.py                # Python ctypes interface for streaming chunked 3D RAG assembly
│   └── metrics.py                      # Adapted Rand Error (ARE, Eq. 13), VI (bits, Eq. 14), Max Regret (Eq. 15)
├── scripts/
│   ├── run_ego.py                      # General CLI for running EGO, ablation presets, or BBA plug-in
│   └── verify_synthetic.py             # Self-contained synthetic test suite (runs in < 5 s, no EM download)
└── examples/
    └── synthetic_conflict_graph.json   # Minimal synthetic 3D RAG with localized cross-membrane conflict
```

---

## Requirements & Build

- **OS / Compiler**: Linux (including WSL2) with a C++17 compiler (`g++ >= 9`, tested with `g++ 13.3.0`) and `make`. No CUDA, Boost, or CMake is required.
- **Python**: Python `>= 3.10` with `numpy >= 1.22` (`scipy >= 1.9` recommended for faster sparse contingency metrics).

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Compile C++17 shared libraries (build/libego_core.so, build/libego_stream_rag.so)
#    and execute standalone C++17 DMRC unit tests
make test
```

Compilation uses `-O3 -std=c++17 -DNDEBUG -fPIC -fno-fast-math -ffp-contract=off` and links with `-Wl,-z,defs` with zero GPU/CUDA runtime dependencies.

---

## Quick Start (Synthetic Verification in < 10 Seconds)

Run the self-contained verification suite (requires zero external EM datasets):

```bash
CUDA_VISIBLE_DEVICES="" python3 scripts/verify_synthetic.py
```

This script verifies:
1. **Proposition 1 / Fig. 3 exact separation** of equal-net-weight interfaces using the compiled C++17 exact energy evaluator.
2. **Bit-exact equivalence** between monolithic and streaming chunked 3D RAG builders on a synthetic `16 × 64 × 64` 3D volume.
3. **End-to-end 3D partitioning**: EGO Full vs. linear no-conflict control ($\lambda = 0$), strict monotone energy descent, and bit-identical determinism across repeats.
4. **Single-pass BBA plug-in** strict refinement, exact energy-drop verification, and merge-VI reduction on an over-merged external partition.
5. **Zero-GPU linkage** check (`/proc/self/maps` on Linux) and CLI execution on `examples/synthetic_conflict_graph.json`.

You can also run the CLI directly on the bundled synthetic graph:

```bash
# Default fixed-parameter EGO
python3 scripts/run_ego.py --input examples/synthetic_conflict_graph.json --deterministic

# Compare against linear no-conflict control (lambda = 0)
python3 scripts/run_ego.py --input examples/synthetic_conflict_graph.json --preset EGO_NoConflict --deterministic

# Run single-pass BBA plug-in on an external over-merged partition
python3 scripts/run_ego.py --input examples/synthetic_conflict_graph.json --use-embedded-seed --deterministic
```

---

## Python API Usage

### Full EGO Solver from 3D Boundary Probabilities & Superpixels

```python
import numpy as np
from ego import build_graph, load_default_config, solve_graph, evaluate_segmentation

# boundary_probs: float32 (3, Z, Y, X) in [0, 1] (pass 1.0 - affinities if starting from affinities)
# superpixels:    uint32  (Z, Y, X) dense IDs in [0, n_sp - 1]
graph = build_graph(boundary_probs, superpixels)
params = load_default_config()  # exact Supplement Table S1 defaults

labels, draft_labels, info = solve_graph(
    graph["n_sp"], graph["sp_vol"], graph["uv"], graph["q"], graph["edge_contact"],
    raw_cost=graph["raw_cost"],
    edge_hist=graph["edge_hist"],
    sp_box=graph["sp_box"],
    edge_sheet=graph["edge_sheet"],
    params=params,
)
seg_3d = labels[superpixels]
```

### Single-Pass BBA Plug-in for External Solver Outputs

```python
from ego import run_bba_plugin, load_default_config

audited_labels, audit_info = run_bba_plugin(
    graph["n_sp"], graph["sp_vol"], graph["uv"], graph["q"], graph["edge_contact"],
    external_labels,
    raw_cost=graph["raw_cost"],
    edge_hist=graph["edge_hist"],
    sp_box=graph["sp_box"],
    edge_sheet=graph["edge_sheet"],
    params=load_default_config(),
)
```

---

## Fixed Parameter Configuration

All experiments across all five 3D EM benchmarks share a single fixed parameter file ([`configs/ego_default.json`](configs/ego_default.json)) without per-volume retuning (Supplement Table S1):

| Group | Parameter / Symbol | Config Key | Fixed Value | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| Core objective | $\lambda,\; r_0$ | `lam`, `r0` | `0.7`, `0.22` | Conflict weight & smoothing ($r_0^{\mathrm{eff}} = r_0 w_{\mathrm{ref}} = 5.5$) |
| Core objective | $\beta$ | `beta` | `0.0009` | Volume negative-entropy weight ($\beta_{\mathrm{eff}} = \beta / v_{\mathrm{ref}} = 2 \times 10^{-5}$) |
| Audit budget | $B_E$ | `audit_max_total_edges` | `200000` | Per-pass internal-edge budget for Pre-BBA and Post-BBA |
| Scale references | $a_{\mathrm{ref}},\; v_{\mathrm{ref}},\; w_{\mathrm{ref}}$ | `a_ref`, `v_ref`, `w_ref` | `45.0`, `45.0`, `25.0` | Area, volume, and conflict reference scales |
| LBCR spatial box | $\rho_{\mathrm{patch}},\; \eta_{\mathrm{sp}},\; \tau$ | `patch_rho`, `sp_eta`, `sp_tau` | `2.0`, `1.5`, `0.35` | $4 \times 32 \times 32$ box support factor and sheet membrane residual |
| DMRC init | $R_{\max},\; P_{\max},\; b_{\mathrm{coarse}}$ | `init_mode=16` | `16`, `10`, `0.7` | Single-core CPU multi-round contraction + 16-bin histogram tail filter |
| Local QPBO | $\theta_{\mathrm{qpbo}},\; \text{cap}$ | `min_wn_qpbo=0.5`, `max_evac_frac=0.5` | `12.5`, `0.5` | Trigger threshold ($0.5 w_{\mathrm{ref}}$) and half-volume transfer cap |
| BBA limits | $V_{\max},\; E_{\max},\; T_{\max}$ | `audit_max_comp_sps`, `audit_max_comp_edges`, `audit_budget_ms` | `4096`, `32768`, `200.0` ms | Per-cluster limits and soft per-pass timer (set `0.0` for strict determinism) |

EGO component and parameter ablation presets from Table 5 and Supplement Tables S2–S4 (excluding external linear controls such as SCC and the two BBA candidate-ordering ablations in Table S2(a)) are predefined in [`configs/ego_ablations.json`](configs/ego_ablations.json).

---

## Public 3D EM Benchmark Datasets

This repository does not redistribute raw EM datasets or third-party neural frontend checkpoints. All five public benchmarks evaluated in the paper are available from their original providers:

| Benchmark | Species / Modality | Spacing $(z, y, x)$ | Primary / Stress Crops | Public Source |
| :--- | :--- | :--- | :--- | :--- |
| **CREMI** (A, B, C) | *Drosophila* / ssTEM | $40 \times 4 \times 4\text{ nm}$ | $100 \times 1250^2$ ($z[25, 125)$) | https://cremi.org/ |
| **Hemibrain** (`roi_1`, `roi_2`) | *Drosophila* / FIB-SEM | $8 \times 8 \times 8\text{ nm}$ | `roi_1` $1280^3$; `roi_2` $1792^3$, $2048^3$ | Scheffer et al., *eLife* 2020 (Janelia neuPrint / GCS) |
| **SNEMI3D** (`AC3`, `AC4`) | Mouse cortex / SEM | $29 \times 6 \times 6\text{ nm}$ | `AC3` $180 \times 1024^2$ (trained on `AC4`) | Kasthuri et al., *Cell* 2015 |
| **Wafer4** | Mouse cortex / SEM | $35 \times 8 \times 8\text{ nm}$ | `test_z25` $25 \times 1250^2$ ($z[100, 125)$) | Liu et al., *CVPR* 2024 (CAD) |
| **FIB-25** | *Drosophila* / FIB-SEM | $8 \times 8 \times 8\text{ nm}$ | `z520` $520^3$ | Takemura et al., *PNAS* 2015 / Funke Lab LSD |

To run EGO on any custom volume, export a RAG to `.npz` (keys `n_sp`, `sp_vol`, `uv`, `q`, `edge_contact`, `edge_hist`, `sp_box`, `edge_sheet`) or build it directly from 3D boundary probabilities and watershed superpixels via `ego.build_graph` / `ego.build_streaming_rag`, then invoke `scripts/run_ego.py`.

---

## Citation

If you find this code or method useful in your research, please cite:

```bibtex
@article{fan2026ego,
  title={Spatial Conflict-Aware Signed Graph Partitioning for {3D} Neuron Segmentation},
  author={Fan, Yulong and Li, Peipei},
  journal={Pattern Recognition},
  year={2026},
  note={Manuscript under review}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
