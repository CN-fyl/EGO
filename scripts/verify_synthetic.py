#!/usr/bin/env python3
"""Self-contained synthetic verification suite for EGO (zero external datasets required).

Validates the entire EGO pipeline in a few seconds:
  1. Proposition 1 (Fig. 3) exact numerical separation of equal-net-weight interfaces.
  2. Monolithic vs. streaming chunked 3D RAG bit-exact equivalence on a synthetic 3D volume.
  3. End-to-end EGO Full vs. linear (lam=0) partitioning on a 3D synthetic multi-neurite volume
     containing a localized cross-membrane leak and isolated noise.
  4. Strict energy monotone descent, end-to-end determinism, and zero GPU/CUDA linkage.
  5. Single-pass BBA plug-in strict refinement and exact energy accounting on an over-merged
     external partition.
  6. End-to-end CLI execution on examples/synthetic_conflict_graph.json.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ego import (
    build_graph,
    build_streaming_rag,
    eval_energy,
    evaluate_segmentation,
    load_ablation_config,
    load_default_config,
    run_bba_plugin,
    solve_graph,
)


def _prob_from_weight(w: float, a_e: float, a_ref: float = 45.0) -> float:
    """Invert Eq. (2): w = (a_e / a_ref) * ln((1 - q) / q)."""
    logit = w * (a_ref / a_e)
    return 1.0 / (1.0 + math.exp(logit))


def test_proposition_1_figure_3() -> None:
    """Verify Proposition 1 and exact Fig. 3 5-edge construction using the C++17 energy evaluator."""
    params = load_default_config()
    sv = np.array([1800, 1800], dtype=np.uint32)
    sb = np.array([0, 0], dtype=np.uint32)
    a_e = 180

    # Fig. 3(a): Clean interface I1 with M = 5 positive edges (+0.3 x 5) => S = +1.5, w_1^- = 0
    w_a = [0.3, 0.3, 0.3, 0.3, 0.3]
    uv_a = np.tile(np.array([[0, 1]], dtype=np.uint32), (len(w_a), 1))
    q_a = np.array([_prob_from_weight(w, a_e) for w in w_a], dtype=np.float32)
    c_a = np.full(len(w_a), a_e, dtype=np.uint32)
    es_a = np.zeros(len(w_a), dtype=np.float32)

    e_a_sep = eval_energy(2, sv, uv_a, q_a, c_a, np.array([0, 1], np.uint32), sp_box=sb, edge_sheet=es_a, params=params)
    e_a_mrg = eval_energy(2, sv, uv_a, q_a, c_a, np.array([0, 0], np.uint32), sp_box=sb, edge_sheet=es_a, params=params)
    de_a = e_a_mrg["total"] - e_a_sep["total"]
    expected_d = 0.072 * math.log(2.0)
    assert abs((e_a_mrg["vol"] - e_a_sep["vol"]) - expected_d) < 1e-6, "Volume increment D mismatch"
    assert abs(de_a - (expected_d - 1.5)) < 1e-4 and de_a < 0.0, f"Interface (a) should merge, got dE={de_a}"

    # Fig. 3(a, c): Noisy variant of I1 adding one -0.5 edge (|-0.5| > 0.3 so MWS vetoes it first)
    # Net weight S' = +1.0, W^- = 1.0, rho = 160/161, lambda*psi ~ 0.106, dE' ~ -0.844 < 0
    w_an = w_a + [-0.5]
    assert abs(-0.5) > max(w_a), "Noisy negative edge must dominate +0.3 positive edges under MWS"
    uv_an = np.tile(np.array([[0, 1]], dtype=np.uint32), (len(w_an), 1))
    q_an = np.array([_prob_from_weight(w, a_e) for w in w_an], dtype=np.float32)
    c_an = np.full(len(w_an), a_e, dtype=np.uint32)
    es_an = np.zeros(len(w_an), dtype=np.float32)
    e_an_sep = eval_energy(2, sv, uv_an, q_an, c_an, np.array([0, 1], np.uint32), sp_box=sb, edge_sheet=es_an, params=params)
    e_an_mrg = eval_energy(2, sv, uv_an, q_an, c_an, np.array([0, 0], np.uint32), sp_box=sb, edge_sheet=es_an, params=params)
    de_an = e_an_mrg["total"] - e_an_sep["total"]
    assert abs(de_an - (-0.8436)) < 2e-3 and de_an < 0.0, f"Noisy (a) should tolerate noise and merge, got dE={de_an}"

    # Fig. 3(b): Conflicted interface I2 with matched M = 5 edges (+1.4, +1.2, +1.3, +0.8, -3.2) => S = +1.5
    # Only the +1.2 edge carries sheet membrane residual (s_e = 0.40, r_e = 6/13), yielding W^- = 2*(3.2 + 6/13), P ~ 2.745
    w_b = [1.4, 1.2, 1.3, 0.8, -3.2]
    assert len(w_b) == len(w_a) == 5 and abs(sum(w_b) - sum(w_a)) < 1e-12
    uv_b = np.tile(np.array([[0, 1]], dtype=np.uint32), (len(w_b), 1))
    q_b = np.array([_prob_from_weight(w, a_e) for w in w_b], dtype=np.float32)
    c_b = np.full(len(w_b), a_e, dtype=np.uint32)
    es_b = np.array([0.0, 0.40, 0.0, 0.0, 0.0], dtype=np.float32)
    e_b_sep = eval_energy(2, sv, uv_b, q_b, c_b, np.array([0, 1], np.uint32), sp_box=sb, edge_sheet=es_b, params=params)
    e_b_mrg = eval_energy(2, sv, uv_b, q_b, c_b, np.array([0, 0], np.uint32), sp_box=sb, edge_sheet=es_b, params=params)
    p_b = e_b_mrg["conflict"] - e_b_sep["conflict"]
    de_b = e_b_mrg["total"] - e_b_sep["total"]
    assert abs(p_b - 2.7455) < 2e-3, f"Conflict penalty P mismatch: got {p_b:.4f}"
    assert abs(de_b - 1.2954) < 2e-3 and de_b > 0.0, f"Conflicting interface (b) must be rejected, got dE={de_b}"

    print(
        f"[PASS] 1. Proposition 1 (Fig. 3 exact 5-edge separation): "
        f"dE(I1)={de_a:+.4f} < 0, dE(I1+noise)={de_an:+.4f} < 0, "
        f"P(I2)={p_b:.4f}, dE(I2)={de_b:+.4f} > 0"
    )


def _make_synthetic_3d_volume():
    """Create a 16x64x64 synthetic 3D EM volume with 4 neurites and localized cross-membrane conflicts.

    Volume layout:
      - Four distinct 3D neurite tubes (GT labels 1..4) partitioned into a 4x4x4 grid of
        4x16x16 superpixels (64 superpixels total, 1024 voxels each):
          * Neurite 1 (y < 16, x < 32) and Neurite 2 (y >= 16, x < 32), separated at Y = 16
            (strictly inside 3D box b_y = 0).
          * Neurite 3 (y < 48, x >= 32) and Neurite 4 (y >= 48, x >= 32), separated at Y = 48
            (strictly inside 3D box b_y = 1).
      - True intra-neurite boundaries: low boundary probability (~0.08), plus one isolated noisy
        boundary patch and one moderately weak Z-seam (p=0.36) deferred by DMRC to the main loop.
      - Cross-neurite membranes at Y=16 (x<32) and Y=48 (x>=32): localized strong membrane patches
        (p=0.80, w_e ~ -1.97) coexist inside the same 4x32x32 3D box with leaky attractive faces
        (q50=0.14, w_e ~ +2.58, net linear cut weight +0.61 > 0), causing linear multicut (lam=0)
        to falsely merge neurites while EGO's LBCR conflict gating cleanly separates all four.
    """
    nz, ny, nx = 16, 64, 64
    rng = np.random.default_rng(2026)

    gt = np.zeros((nz, ny, nx), dtype=np.uint32)
    gt[:, :16, :32] = 1
    gt[:, 16:, :32] = 2
    gt[:, :48, 32:] = 3
    gt[:, 48:, 32:] = 4

    # Superpixels: 4x4x4 grid of 4x16x16 tiles -> 64 superpixels (block-aligned with 8x32x32 tiles)
    sp = np.zeros((nz, ny, nx), dtype=np.uint32)
    sid = 0
    for iz in range(4):
        for iy in range(4):
            for ix in range(4):
                sp[iz * 4:(iz + 1) * 4, iy * 16:(iy + 1) * 16, ix * 16:(ix + 1) * 16] = sid
                sid += 1
    n_sp = sid

    # Boundary probabilities P_c(x) in [0, 1] (higher = stronger membrane signal)
    bprob = np.clip(rng.normal(0.08, 0.02, size=(3, nz, ny, nx)), 0.01, 0.25).astype(np.float32)

    # Isolated noisy membrane patch inside neurite 2 (y=32, z in [0,4), x in [4,8)) -> noise tolerance
    bprob[1, 1:3, 32, 4:8] = 0.62

    # Moderately weak intra-neurite Z-seam inside neurite 3 (p=0.36 -> ln((1-p)/p)=0.575 < b_coarse=0.7)
    # so DMRC defers merging it to the main merge loop (exercising strict monotone descent).
    bprob[0, 8, :48, 32:] = 0.36

    # Clear membrane wall at X=32 separating {1,2} from {3,4}
    bprob[2, :, :, 32] = 0.88

    # Equal-net-weight conflicting membranes strictly inside 3D boxes:
    #   - Y=16 for x in [0, 32)  (inside box b_y=0)
    #   - Y=48 for x in [32, 64) (inside box b_y=1)
    bprob[1, :, 16, :32] = 0.14
    bprob[1, :, 48, 32:] = 0.14
    for z0, x_rep, x_strip in [
        (0, slice(0, 16), slice(18, 24)),
        (4, slice(16, 32), slice(2, 8)),
        (8, slice(0, 16), slice(18, 24)),
        (12, slice(16, 32), slice(2, 8)),
    ]:
        bprob[1, z0:z0 + 4, 16, x_rep] = 0.80
        bprob[1, z0:z0 + 4, 16, x_strip] = 0.85
    for z0, x_rep, x_strip in [
        (0, slice(32, 48), slice(50, 56)),
        (4, slice(48, 64), slice(34, 40)),
        (8, slice(32, 48), slice(50, 56)),
        (12, slice(48, 64), slice(34, 40)),
    ]:
        bprob[1, z0:z0 + 4, 48, x_rep] = 0.80
        bprob[1, z0:z0 + 4, 48, x_strip] = 0.85

    return bprob, sp, gt, n_sp


def test_monolithic_vs_streaming_rag_and_3d_solve() -> None:
    """Verify bit-exact streaming RAG equivalence and end-to-end 3D EGO segmentation."""
    bprob, sp_orig, gt, _ = _make_synthetic_3d_volume()
    nz, ny, nx = sp_orig.shape
    bz, by, bx = 8, 32, 32
    grid = (nz // bz, ny // by, nx // bx)

    # Re-index block-local superpixels to match streaming chunked block assignment
    block_sps = {}
    sp_global = np.empty_like(sp_orig)
    offset = 0
    for iz in range(grid[0]):
        for iy in range(grid[1]):
            for ix in range(grid[2]):
                sub = sp_orig[iz * bz:(iz + 1) * bz, iy * by:(iy + 1) * by, ix * bx:(ix + 1) * bx]
                _, inv = np.unique(sub, return_inverse=True)
                sp_loc = inv.reshape(sub.shape).astype(np.uint32)
                block_sps[(iz, iy, ix)] = sp_loc
                sp_global[iz * bz:(iz + 1) * bz, iy * by:(iy + 1) * by, ix * bx:(ix + 1) * bx] = sp_loc + offset
                offset += int(sp_loc.max()) + 1
    n_sp = offset

    # 2a. Streaming chunked RAG vs. monolithic C++ RAG
    g_stream = build_streaming_rag(bprob, block_sps, grid, (bz, by, bx), halo=2)
    g_mono = build_graph(bprob, sp_global, n_sp)

    assert g_stream["n_sp"] == g_mono["n_sp"] == n_sp
    assert np.array_equal(g_stream["sp_vol"], g_mono["sp_vol"]), "sp_vol mismatch"
    assert np.array_equal(g_stream["sp_box"], g_mono["sp_box"]), "sp_box mismatch"
    assert np.array_equal(g_stream["uv"], g_mono["uv"]), "uv mismatch"
    assert np.array_equal(g_stream["edge_contact"], g_mono["edge_contact"]), "edge_contact mismatch"
    assert np.array_equal(g_stream["edge_hist"], g_mono["edge_hist"]), "edge_hist mismatch"
    assert np.array_equal(g_stream["q"], g_mono["q"]), "q50 mismatch"
    max_es_diff = float(np.max(np.abs(g_stream["edge_sheet"] - g_mono["edge_sheet"])))
    assert max_es_diff < 1e-6, f"edge_sheet mismatch: {max_es_diff}"
    print(
        f"[PASS] 2. Monolithic vs. Streaming Chunked RAG bit-exact check: "
        f"n_sp={n_sp}, edges={len(g_stream['uv'])}, seam_edges={int(g_stream['seam_mask'].sum())}, "
        f"max|sheet_diff|={max_es_diff:.2e}"
    )

    # 2b. Solve with EGO Full (deterministic) vs. linear no-conflict control (lam=0)
    cfg_full = load_ablation_config("EGO_Full_Deterministic")
    cfg_noconf = load_ablation_config("EGO_NoConflict")
    cfg_noconf["audit_budget_ms"] = 0.0

    lbl_full, draft_full, info_full = solve_graph(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"],
        raw_cost=g_stream["raw_cost"], edge_hist=g_stream["edge_hist"],
        sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    lbl_full_rep, draft_rep, _ = solve_graph(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"],
        raw_cost=g_stream["raw_cost"], edge_hist=g_stream["edge_hist"],
        sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    assert np.array_equal(lbl_full, lbl_full_rep) and np.array_equal(draft_full, draft_rep), \
        "Deterministic EGO produced differing outputs across repeated runs"

    # Monotone energy descent check (Proposition S1)
    e_draft = eval_energy(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"], draft_full,
        edge_hist=g_stream["edge_hist"], sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    e_final = eval_energy(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"], lbl_full,
        edge_hist=g_stream["edge_hist"], sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    assert e_final["total"] <= e_draft["total"] + 1e-6, \
        f"Monotone descent violated: final={e_final['total']} > draft={e_draft['total']}"

    lbl_noconf, _, _ = solve_graph(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"],
        raw_cost=g_stream["raw_cost"], edge_hist=g_stream["edge_hist"],
        sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_noconf,
    )

    m_full = evaluate_segmentation(gt, lbl_full[sp_global])
    m_noconf = evaluate_segmentation(gt, lbl_noconf[sp_global])
    assert info_full["merges"] >= 1, "Main merge loop should perform at least one merge after DMRC"
    assert e_final["total"] < e_draft["total"], "Main loop should strictly decrease full energy"
    assert m_full["are"] < m_noconf["are"] and m_full["vi_total"] < m_noconf["vi_total"], \
        f"Expected EGO Full to outperform lam=0 on synthetic 3D conflict volume: {m_full} vs {m_noconf}"
    print(
        f"[PASS] 3. Synthetic 3D volume (16x64x64, 4 neurites): "
        f"EGO Full ARE={m_full['are']:.4f}, VI={m_full['vi_total']:.4f} "
        f"(clusters={int(m_full['n_pred_clusters'])}, merges={info_full['merges']}) | "
        f"NoConflict (lam=0) ARE={m_noconf['are']:.4f}, VI={m_noconf['vi_total']:.4f} "
        f"(clusters={int(m_noconf['n_pred_clusters'])}) | "
        f"Energy {e_draft['total']:.2f} -> {e_final['total']:.2f} (strictly monotone, deterministic)"
    )

    # 2c. Single-pass BBA plug-in on an artificially over-merged external partition (all 4 neurites fused)
    merged_seed = np.zeros(n_sp, dtype=np.uint32)
    e_seed = eval_energy(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"], merged_seed,
        edge_hist=g_stream["edge_hist"], sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    audited, audit_info = run_bba_plugin(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"],
        merged_seed,
        raw_cost=g_stream["raw_cost"], edge_hist=g_stream["edge_hist"],
        sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    e_audited = eval_energy(
        n_sp, g_stream["sp_vol"], g_stream["uv"], g_stream["q"], g_stream["edge_contact"], audited,
        edge_hist=g_stream["edge_hist"], sp_box=g_stream["sp_box"], edge_sheet=g_stream["edge_sheet"],
        params=cfg_full,
    )
    assert audit_info["merges"] == 0 and audit_info["evacs"] == 0
    assert audit_info["audit"]["splits"] >= 1, "Single-pass BBA should split the over-merged cluster"
    actual_delta = e_audited["total"] - e_seed["total"]
    expected_delta = -audit_info["audit_energy_gain"]
    assert abs(actual_delta - expected_delta) <= 1e-3, \
        f"BBA energy mismatch: actual={actual_delta} vs expected={expected_delta}"
    m_seed = evaluate_segmentation(gt, merged_seed[sp_global])
    m_aud = evaluate_segmentation(gt, audited[sp_global])
    assert m_aud["vi_merge"] < m_seed["vi_merge"], "BBA plug-in must strictly reduce Merge VI"
    print(
        f"[PASS] 4. Single-pass BBA plug-in on over-merged seed: "
        f"splits={audit_info['audit']['splits']}, Merge VI {m_seed['vi_merge']:.4f} -> {m_aud['vi_merge']:.4f}, "
        f"dE={actual_delta:.2f} (exact match)"
    )


def test_zero_gpu_linkage() -> None:
    """Confirm zero CUDA/GPU runtime libraries are loaded in the process (Linux)."""
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        maps_txt = maps_path.read_text(encoding="utf-8", errors="ignore")
        gpu_hits = re.findall(r"/(?:libcuda|libcudart|libnvrtc|libcublas)[^\s]*", maps_txt)
        assert not gpu_hits, f"Unexpected GPU libraries loaded: {gpu_hits}"
        print("[PASS] 5. Zero-GPU runtime check: 0 CUDA shared libraries mapped in /proc/self/maps")
    else:
        print("[PASS] 5. Zero-GPU runtime check skipped (/proc/self/maps unavailable on this OS)")


def test_cli_synthetic_example() -> None:
    """Run scripts/run_ego.py on examples/synthetic_conflict_graph.json (Full vs. NoConflict vs. BBA)."""
    example_path = REPO_ROOT / "examples" / "synthetic_conflict_graph.json"
    assert example_path.is_file(), f"Missing synthetic example: {example_path}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")

    def run_cli(*extra_args: str) -> dict:
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "run_ego.py"),
               "--input", str(example_path), "--deterministic", *extra_args]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)

    full_out = run_cli("--preset", "EGO_Full")
    noconf_out = run_cli("--preset", "EGO_NoConflict")
    bba_out = run_cli("--use-embedded-seed")

    assert full_out["metrics"]["are"] < noconf_out["metrics"]["are"], \
        f"Expected EGO Full ARE < NoConflict ARE on example graph: {full_out['metrics']} vs {noconf_out['metrics']}"
    assert full_out["metrics"]["vi_total"] < noconf_out["metrics"]["vi_total"], \
        f"Expected EGO Full VI < NoConflict VI on example graph"
    assert bba_out["solver_info"]["audit"]["splits"] >= 1, \
        "Expected BBA plug-in to split the embedded over-merged seed"
    print(
        f"[PASS] 6. CLI example ({example_path.name}): "
        f"EGO Full ARE={full_out['metrics']['are']:.4f}, VI={full_out['metrics']['vi_total']:.4f} "
        f"vs NoConflict ARE={noconf_out['metrics']['are']:.4f}, VI={noconf_out['metrics']['vi_total']:.4f} | "
        f"BBA plug-in splits={bba_out['solver_info']['audit']['splits']}, "
        f"post-BBA ARE={bba_out['metrics']['are']:.4f}"
    )


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    test_proposition_1_figure_3()
    test_monolithic_vs_streaming_rag_and_3d_solve()
    test_zero_gpu_linkage()
    test_cli_synthetic_example()
    print("\nAll EGO synthetic verification checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
