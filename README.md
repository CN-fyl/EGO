# EGO

C++17 and Python implementation of Evidence-Gated Optimization (EGO) for *Spatial Conflict-Aware Signed Graph Partitioning for 3D Neuron Segmentation*.

EGO is a training-free, pure-CPU signed-graph partitioning solver for 3D EM neuron superpixel agglomeration. It resolves localized spatial membrane conflicts without per-volume threshold tuning, and includes a chunked streaming 3D region adjacency graph (RAG) builder and a single-pass Bounded-Budget Auditing (BBA) plug-in for auditing partitions from external solvers.

## Core Components

- `cpp/ego_core.cpp`, `cpp/dmrc_cpu.{hpp,cpp}`: pure-CPU C++17 EGO solver, exact energy evaluator, and DMRC initialization.
- `cpp/stream_rag.cpp`: streaming chunked 3D RAG builder for block interiors and cross-block seams.
- `cpp/tests/test_dmrc_cpu.cpp`: standalone C++17 unit tests for DMRC.
- `ego/solver.py`, `ego/streaming_rag.py`, `ego/metrics.py`: Python `ctypes` bindings for graph construction, solving, BBA auditing, and evaluation metrics.
- `configs/ego_default.json`, `configs/ego_ablations.json`: fixed default solver parameters and ablation presets.
- `scripts/run_ego.py`, `scripts/verify_synthetic.py`: CLI runner and self-contained synthetic verification suite.
- `examples/synthetic_conflict_graph.json`: minimal synthetic 3D conflict graph for quick testing.

## Build & Quick Start

Requires Linux or WSL2 with `g++ >= 9`, `make`, and Python `>= 3.10` (`numpy`; `scipy` optional).

```bash
pip install -r requirements.txt
make test
python3 scripts/verify_synthetic.py
python3 scripts/run_ego.py --input examples/synthetic_conflict_graph.json --deterministic
```

## Python Usage

```python
from ego import build_graph, load_default_config, solve_graph

graph = build_graph(boundary_probs, superpixels)  # float32 (3, Z, Y, X), uint32 (Z, Y, X)
labels, _, _ = solve_graph(
    graph["n_sp"], graph["sp_vol"], graph["uv"], graph["q"], graph["edge_contact"],
    raw_cost=graph["raw_cost"], edge_hist=graph["edge_hist"],
    sp_box=graph["sp_box"], edge_sheet=graph["edge_sheet"],
    params=load_default_config(),
)
seg_3d = labels[superpixels]
```

Use `run_bba_plugin` to apply single-pass BBA auditing to external partitions, or `build_streaming_rag` for chunked 3D volumes.

## Configuration & License

Fixed default parameters and ablation presets are defined in `configs/ego_default.json` and `configs/ego_ablations.json`.

This repository does not include raw EM datasets, and the code is released under the [MIT License](LICENSE).
