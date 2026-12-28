#!/usr/bin/env python3
"""Command-line interface for running EGO on a Region Adjacency Graph (RAG).

Supports:
  - JSON graph files (such as examples/synthetic_conflict_graph.json)
  - NPZ archives containing keys: n_sp, sp_vol, uv, q, edge_contact, edge_hist, sp_box, edge_sheet
    (also accepts short keys sv, c, h, sb, es, rc)
  - Directory of .npy files with meta.json (same layout used for large-scale volumes)
  - Full EGO solve, named ablation presets, or single-pass BBA plug-in mode (--audit-seed)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ego import (
    eval_energy,
    evaluate_segmentation,
    load_ablation_config,
    load_default_config,
    make_raw_cost,
    run_bba_plugin,
    solve_graph,
)


def _pick(mapping: Dict[str, Any], *keys: str, required: bool = True):
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    if required:
        raise KeyError(f"Missing required graph field; expected one of {keys}")
    return None


def load_graph_input(path: Path) -> Dict[str, Any]:
    """Load a RAG from .json, .npz, or a directory of .npy arrays."""
    if path.is_dir():
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        raw: Dict[str, Any] = {"n_sp": int(meta["n_sp"])}
        for name in ("sp_vol", "sv", "uv", "q", "edge_contact", "c", "edge_hist", "h",
                     "sp_box", "sb", "edge_sheet", "es", "raw_cost", "rc", "gt_sp", "external_seed"):
            fp = path / f"{name}.npy"
            if fp.is_file():
                raw[name] = np.load(fp, allow_pickle=False)
    elif path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
    else:
        raise ValueError(f"Unsupported input format: {path} (expected .json, .npz, or directory)")

    sp_vol = np.asarray(_pick(raw, "sp_vol", "sv"), dtype=np.uint32).reshape(-1)
    n_sp = int(raw.get("n_sp", len(sp_vol)))
    uv = np.asarray(_pick(raw, "uv"), dtype=np.uint32).reshape(-1, 2)
    q = np.asarray(_pick(raw, "q"), dtype=np.float32).reshape(-1)
    edge_contact = np.asarray(_pick(raw, "edge_contact", "c"), dtype=np.uint32).reshape(-1)
    eh = _pick(raw, "edge_hist", "h", required=False)
    sb = _pick(raw, "sp_box", "sb", required=False)
    es = _pick(raw, "edge_sheet", "es", required=False)
    rc = _pick(raw, "raw_cost", "rc", required=False)
    gt_sp = _pick(raw, "gt_sp", "gt_labels", required=False)
    ext_seed = _pick(raw, "external_seed", required=False)

    return {
        "n_sp": n_sp,
        "sp_vol": sp_vol,
        "uv": uv,
        "q": q,
        "edge_contact": edge_contact,
        "edge_hist": np.asarray(eh, dtype=np.uint32).reshape(-1, 16) if eh is not None else None,
        "sp_box": np.asarray(sb, dtype=np.uint32).reshape(-1) if sb is not None else None,
        "edge_sheet": np.asarray(es, dtype=np.float32).reshape(-1) if es is not None else None,
        "raw_cost": np.asarray(rc, dtype=np.float32).reshape(-1) if rc is not None else make_raw_cost(q),
        "gt_sp": np.asarray(gt_sp, dtype=np.uint32).reshape(-1) if gt_sp is not None else None,
        "external_seed": np.asarray(ext_seed, dtype=np.uint32).reshape(-1) if ext_seed is not None else None,
    }


def expand_sp_labels_to_voxels(sp_labels: np.ndarray, sp_vol: np.ndarray) -> np.ndarray:
    """Expand per-superpixel labels into a flat volume-weighted array for exact voxel ARE/VI."""
    return np.repeat(np.asarray(sp_labels, dtype=np.uint32), np.asarray(sp_vol, dtype=np.int64))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EGO signed-graph partitioning on a 3D RAG.")
    parser.add_argument("--input", type=Path, required=True, help="Input RAG (.json, .npz, or directory)")
    parser.add_argument("--config", type=Path, default=None, help="Path to default parameter JSON (default: configs/ego_default.json)")
    parser.add_argument("--preset", type=str, default="EGO_Full", help="Preset name in configs/ego_ablations.json (default: EGO_Full)")
    parser.add_argument("--deterministic", action="store_true", help="Disable the 200 ms soft audit timer (audit_budget_ms=0.0)")
    parser.add_argument("--audit-seed", type=Path, default=None, help="Optional .npy/.json external partition to refine via single-pass BBA plug-in")
    parser.add_argument("--use-embedded-seed", action="store_true", help="Run single-pass BBA plug-in using embedded 'external_seed' in the input file")
    parser.add_argument("--output-labels", type=Path, default=None, help="Optional output .npy path for predicted superpixel labels")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output .json path for solver summary and metrics")
    args = parser.parse_args()

    graph = load_graph_input(args.input)
    params = load_ablation_config(args.preset, default_config_path=args.config)
    if args.deterministic:
        params["audit_budget_ms"] = 0.0

    seed: Optional[np.ndarray] = None
    if args.audit_seed is not None:
        if args.audit_seed.suffix.lower() == ".json":
            seed = np.asarray(json.loads(args.audit_seed.read_text(encoding="utf-8")), dtype=np.uint32)
        else:
            seed = np.asarray(np.load(args.audit_seed, allow_pickle=False), dtype=np.uint32)
    elif args.use_embedded_seed:
        if graph["external_seed"] is None:
            raise ValueError("--use-embedded-seed requested, but input has no 'external_seed' field")
        seed = graph["external_seed"]

    t0 = time.perf_counter()
    if seed is not None:
        mode = "single_pass_bba_plugin"
        labels, info = run_bba_plugin(
            graph["n_sp"], graph["sp_vol"], graph["uv"], graph["q"], graph["edge_contact"],
            seed,
            raw_cost=graph["raw_cost"],
            edge_hist=graph["edge_hist"],
            sp_box=graph["sp_box"],
            edge_sheet=graph["edge_sheet"],
            params=params,
        )
    else:
        mode = "full_ego"
        labels, _, info = solve_graph(
            graph["n_sp"], graph["sp_vol"], graph["uv"], graph["q"], graph["edge_contact"],
            raw_cost=graph["raw_cost"],
            edge_hist=graph["edge_hist"],
            sp_box=graph["sp_box"],
            edge_sheet=graph["edge_sheet"],
            params=params,
        )
    wall_ms = (time.perf_counter() - t0) * 1000.0

    energy = eval_energy(
        graph["n_sp"], graph["sp_vol"], graph["uv"], graph["q"], graph["edge_contact"], labels,
        edge_hist=graph["edge_hist"], sp_box=graph["sp_box"], edge_sheet=graph["edge_sheet"],
        params=params,
    )

    summary: Dict[str, Any] = {
        "input": str(args.input),
        "mode": mode,
        "preset": args.preset,
        "deterministic": bool(args.deterministic or params["audit_budget_ms"] <= 0.0),
        "n_superpixels": graph["n_sp"],
        "n_edges": int(len(graph["uv"])),
        "n_clusters": int(len(np.unique(labels))),
        "wall_ms": round(wall_ms, 3),
        "energy": energy,
        "solver_info": info,
    }

    if graph["gt_sp"] is not None:
        gt_vox = expand_sp_labels_to_voxels(graph["gt_sp"], graph["sp_vol"])
        pred_vox = expand_sp_labels_to_voxels(labels, graph["sp_vol"])
        summary["metrics"] = evaluate_segmentation(gt_vox, pred_vox)

    if args.output_labels is not None:
        args.output_labels.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output_labels, labels)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
