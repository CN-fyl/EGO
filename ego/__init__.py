"""Evidence-Gated Optimization (EGO) for 3D EM Neuron Segmentation."""
from .solver import (
    HBINS,
    build_graph,
    compute_q50_boundary,
    eval_energy,
    load_ablation_config,
    load_default_config,
    make_raw_cost,
    run_bba_plugin,
    solve_graph,
)
from .streaming_rag import build_streaming_rag
from .metrics import compute_max_regret, evaluate_segmentation

__all__ = [
    "HBINS",
    "build_graph",
    "build_streaming_rag",
    "compute_max_regret",
    "compute_q50_boundary",
    "eval_energy",
    "evaluate_segmentation",
    "load_ablation_config",
    "load_default_config",
    "make_raw_cost",
    "run_bba_plugin",
    "solve_graph",
]
