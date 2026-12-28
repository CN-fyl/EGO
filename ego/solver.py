"""Python ctypes interface for the pure-CPU C++17 EGO solver."""
from __future__ import annotations

import ctypes as C
import functools
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB_PATH = REPO_ROOT / "build" / "libego_core.so"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "ego_default.json"
ABLATION_CONFIG_PATH = REPO_ROOT / "configs" / "ego_ablations.json"
HBINS = 16

ENERGY_PARAM_KEYS = (
    "lam", "r0", "beta", "scale_normalize", "b_mode", "area_mode",
    "a_mode", "conflict_mode", "calib_mode", "res_gate", "sp_mode", "patch_mode",
    "v_ref", "a_ref", "w_ref", "alpha_q", "alpha_dyn", "eta_res",
    "sp_eta", "sp_tau", "sp_alpha", "patch_rho",
)


def _resolve_lib_path(lib_path: Optional[Path] = None) -> Path:
    if lib_path is not None:
        return Path(lib_path)
    env_path = os.environ.get("EGO_CORE_LIB")
    if env_path:
        return Path(env_path)
    return DEFAULT_LIB_PATH


@functools.lru_cache(maxsize=4)
def load_native_lib(lib_path: Optional[str] = None) -> C.CDLL:
    """Load and bind the compiled C++17 EGO shared library."""
    path = _resolve_lib_path(Path(lib_path) if lib_path else None)
    if not path.is_file():
        raise FileNotFoundError(
            f"Compiled EGO shared library not found at {path}. "
            "Run `make` from the repository root first."
        )
    lib = C.CDLL(str(path))
    lib.ego_dmrc_backend.restype = C.c_char_p
    lib.ego_dmrc_backend.argtypes = []
    if lib.ego_dmrc_backend() != b"dmrc_cpu_v1_init16":
        raise RuntimeError(f"Unexpected EGO native backend: {lib.ego_dmrc_backend()!r}")
    lib.ego_dmrc_last_stats_json.restype = C.c_char_p
    lib.ego_dmrc_last_stats_json.argtypes = []

    U = C.POINTER(C.c_uint32)
    F = C.POINTER(C.c_float)
    E = C.POINTER(C.c_char)
    D = C.c_double
    DP = C.POINTER(C.c_double)
    UP64 = C.POINTER(C.c_uint64)

    lib.ego_v3_graph_v4.argtypes = [C.c_int, C.c_int, C.c_int, F, U, C.c_uint32, C.c_int, C.c_int, UP64, E, C.c_size_t]
    lib.ego_v3_graph_v4.restype = C.c_void_p
    lib.ego_v3_graph_m.argtypes = [C.c_void_p]
    lib.ego_v3_graph_m.restype = C.c_size_t
    lib.ego_v3_graph_uv.argtypes = [C.c_void_p]
    lib.ego_v3_graph_uv.restype = U
    lib.ego_v3_graph_x.argtypes = [C.c_void_p]
    lib.ego_v3_graph_x.restype = F
    lib.ego_v3_graph_vol.argtypes = [C.c_void_p]
    lib.ego_v3_graph_vol.restype = U
    lib.ego_v3_graph_contact.argtypes = [C.c_void_p]
    lib.ego_v3_graph_contact.restype = U
    lib.ego_v3_graph_hist.argtypes = [C.c_void_p]
    lib.ego_v3_graph_hist.restype = U
    lib.ego_v3_graph_sp_box.argtypes = [C.c_void_p]
    lib.ego_v3_graph_sp_box.restype = U
    lib.ego_v3_graph_sheet.argtypes = [C.c_void_p]
    lib.ego_v3_graph_sheet.restype = F
    lib.ego_v3_graph_free.argtypes = [C.c_void_p]
    lib.ego_v3_graph_free.restype = None

    lib.ego_v3_eval_energy_v4.argtypes = [
        C.c_uint32, C.c_size_t, U, F, U, U, U, U, F, U,
        D, D, D,
        C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int,
        C.c_int, C.c_int,
        C.c_int, C.c_int,
        D, D, D,
        D, D, D,
        D, D, D, D,
        DP, E, C.c_size_t,
    ]
    lib.ego_v3_eval_energy_v4.restype = C.c_int

    lib.ego_v3_solve_v4.argtypes = [
        C.c_uint32, C.c_size_t, U, F, F, U, U, U, U, F,
        D, D, D, D, D,
        C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int,
        C.c_int, C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int,
        D, D, D,
        D, D, D, D,
        D, D, D, D,
        C.c_int, C.c_uint32, C.c_uint32, C.c_uint64, D,
        U, U, UP64, UP64, UP64, E, C.c_size_t,
    ]
    lib.ego_v3_solve_v4.restype = C.c_int

    lib.ego_set_audit_seed.argtypes = [U, C.c_uint32]
    lib.ego_set_audit_seed.restype = None
    lib.ego_read_audit_gain.argtypes = []
    lib.ego_read_audit_gain.restype = D
    return lib


def load_default_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the fixed default EGO solver parameter dictionary (Supplement Table S1)."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data["solver"] if "solver" in data else data)


def load_ablation_config(
    preset: str,
    *,
    default_config_path: Optional[Path] = None,
    ablation_config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load a named ablation preset merged over the default EGO configuration."""
    params = load_default_config(default_config_path)
    path = Path(ablation_config_path) if ablation_config_path is not None else ABLATION_CONFIG_PATH
    presets = json.loads(path.read_text(encoding="utf-8"))["presets"]
    if preset not in presets:
        raise KeyError(f"Unknown preset {preset!r}. Available: {sorted(presets.keys())}")
    params.update(presets[preset])
    return params


def make_raw_cost(q: np.ndarray) -> np.ndarray:
    """Convert boundary probabilities q in [0, 1] to finite log-odds fallback weights."""
    p = 0.001 + 0.998 * np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    return np.log((1.0 - p) / p).astype(np.float32)


def compute_q50_boundary(
    boundary_probs: np.ndarray,
    superpixels: np.ndarray,
    uv: np.ndarray,
) -> np.ndarray:
    """Compute clamped upper-median interface boundary probabilities q_e in [0.0025, 0.9975]."""
    b = np.ascontiguousarray(boundary_probs[:3], dtype=np.float32)
    sp = np.ascontiguousarray(superpixels, dtype=np.uint32)
    uv_u = np.asarray(uv, dtype=np.uint64).reshape(-1, 2)
    if len(uv_u) == 0:
        return np.zeros(0, dtype=np.float32)

    keys = (np.minimum(uv_u[:, 0], uv_u[:, 1]) << np.uint64(32)) | np.maximum(uv_u[:, 0], uv_u[:, 1])
    order = np.argsort(keys)
    s_keys = keys[order]
    edges_id, b_vals = [], []

    def collect(s1: np.ndarray, s2: np.ndarray, b_slice: np.ndarray) -> None:
        mask = s1 != s2
        if not np.any(mask):
            return
        a = s1[mask].astype(np.uint64)
        c = s2[mask].astype(np.uint64)
        k = (np.minimum(a, c) << np.uint64(32)) | np.maximum(a, c)
        idx = np.searchsorted(s_keys, k)
        edges_id.append(order[idx].astype(np.int64))
        b_vals.append(b_slice[mask].astype(np.float32))

    collect(sp[1:], sp[:-1], b[0, 1:])
    collect(sp[:, 1:], sp[:, :-1], b[1, :, 1:])
    collect(sp[:, :, 1:], sp[:, :, :-1], b[2, :, :, 1:])

    all_e = np.concatenate(edges_id)
    all_v = np.concatenate(b_vals)
    ord2 = np.lexsort((all_v, all_e))
    se = all_e[ord2]
    sv = all_v[ord2]
    counts = np.bincount(se, minlength=len(uv_u))
    starts = np.zeros(len(uv_u), dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])
    q_med = sv[starts + (counts >> 1)].astype(np.float64)
    return np.clip(q_med, 0.0025, 0.9975).astype(np.float32)


def build_graph(
    boundary_probs: np.ndarray,
    superpixels: np.ndarray,
    n_sp: Optional[int] = None,
    *,
    return_hist: bool = True,
    return_spatial: bool = True,
    return_prof: bool = False,
    lib_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a 3D Region Adjacency Graph with spatial boxes, histograms, and sheet responses.

    Parameters
    ----------
    boundary_probs : np.ndarray
        Float32 array of shape ``(3, Z, Y, X)`` with face boundary probabilities in ``[0, 1]``
        (if starting from same-instance affinities, pass ``1.0 - affinities``).
    superpixels : np.ndarray
        Uint32 array of shape ``(Z, Y, X)`` with dense superpixel IDs in ``[0, n_sp - 1]``.
    """
    lib = load_native_lib(str(lib_path) if lib_path else None)
    a = np.ascontiguousarray(boundary_probs[:3], dtype=np.float32)
    sp_u = np.ascontiguousarray(superpixels, dtype=np.uint32)
    if a.ndim != 4 or sp_u.ndim != 3 or a.shape[1:] != sp_u.shape:
        raise ValueError(f"Expected boundary_probs (3,Z,Y,X) matching superpixels (Z,Y,X); got {a.shape} and {sp_u.shape}")
    if n_sp is None:
        n_sp = int(sp_u.max()) + 1 if sp_u.size else 0

    nz, ny, nx = sp_u.shape
    err = C.create_string_buffer(2048)
    prof_us = np.zeros(4, dtype=np.uint64)
    h = lib.ego_v3_graph_v4(
        int(nz), int(ny), int(nx),
        a.ctypes.data_as(C.POINTER(C.c_float)),
        sp_u.ctypes.data_as(C.POINTER(C.c_uint32)),
        int(n_sp),
        1 if return_hist else 0,
        1 if return_spatial else 0,
        prof_us.ctypes.data_as(C.POINTER(C.c_uint64)),
        err, len(err),
    )
    if not h:
        raise RuntimeError(err.value.decode("utf-8", errors="replace"))
    try:
        m = int(lib.ego_v3_graph_m(h))
        uv = np.ctypeslib.as_array(lib.ego_v3_graph_uv(h), shape=(m * 2,)).reshape(m, 2).copy() if m else np.zeros((0, 2), np.uint32)
        x = np.ctypeslib.as_array(lib.ego_v3_graph_x(h), shape=(m * 12,)).reshape(m, 12).copy() if m else np.zeros((0, 12), np.float32)
        sp_vol = np.ctypeslib.as_array(lib.ego_v3_graph_vol(h), shape=(int(n_sp),)).copy()
        contact = np.ctypeslib.as_array(lib.ego_v3_graph_contact(h), shape=(m,)).copy() if m else np.zeros(0, np.uint32)
        out: Dict[str, Any] = {
            "n_sp": int(n_sp),
            "uv": uv,
            "features": x,
            "sp_vol": sp_vol,
            "edge_contact": contact,
        }
        if return_hist:
            out["edge_hist"] = (
                np.ctypeslib.as_array(lib.ego_v3_graph_hist(h), shape=(m * HBINS,)).reshape(m, HBINS).copy()
                if m else np.zeros((0, HBINS), np.uint32)
            )
        if return_spatial:
            out["sp_box"] = np.ctypeslib.as_array(lib.ego_v3_graph_sp_box(h), shape=(int(n_sp),)).copy()
            out["edge_sheet"] = (
                np.ctypeslib.as_array(lib.ego_v3_graph_sheet(h), shape=(m,)).copy()
                if m else np.zeros(0, np.float32)
            )
    finally:
        lib.ego_v3_graph_free(h)

    q = compute_q50_boundary(a, sp_u, out["uv"])
    out["q"] = q
    out["raw_cost"] = make_raw_cost(q)
    if return_prof:
        out["prof_ms"] = {
            "vol_ms": float(prof_us[0]) / 1000.0,
            "obs_scan_ms": float(prof_us[1]) / 1000.0,
            "obs_sort_ms": float(prof_us[2]) / 1000.0,
            "group_hist_ms": float(prof_us[3]) / 1000.0,
            "total_ms": float(prof_us.sum()) / 1000.0,
        }
    return out


def eval_energy(
    n_sp: int,
    sp_vol: np.ndarray,
    uv: np.ndarray,
    q: np.ndarray,
    edge_contact: np.ndarray,
    labels: np.ndarray,
    *,
    edge_hist: Optional[np.ndarray] = None,
    sp_box: Optional[np.ndarray] = None,
    edge_sheet: Optional[np.ndarray] = None,
    params: Optional[Dict[str, Any]] = None,
    lib_path: Optional[Path] = None,
    **overrides: Any,
) -> Dict[str, float]:
    """Evaluate exact full EGO energy Eq. (4) = cut + conflict (LBCR) + volume."""
    cfg = load_default_config() if params is None else dict(params)
    cfg.update(overrides)
    lib = load_native_lib(str(lib_path) if lib_path else None)
    U = C.POINTER(C.c_uint32)
    F = C.POINTER(C.c_float)

    uv_c = np.ascontiguousarray(uv, dtype=np.uint32).reshape(-1, 2)
    q_c = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
    sv_c = np.ascontiguousarray(sp_vol, dtype=np.uint32).reshape(-1)
    ec_c = np.ascontiguousarray(edge_contact, dtype=np.uint32).reshape(-1)
    lbl_c = np.ascontiguousarray(labels, dtype=np.uint32).reshape(-1)

    eh_c = np.ascontiguousarray(edge_hist, dtype=np.uint32).reshape(-1, HBINS) if edge_hist is not None else None
    sb_c = np.ascontiguousarray(sp_box, dtype=np.uint32).reshape(-1) if sp_box is not None else None
    es_c = np.ascontiguousarray(edge_sheet, dtype=np.float32).reshape(-1) if edge_sheet is not None else None

    out = np.zeros(4, dtype=np.float64)
    err = C.create_string_buffer(2048)
    rc = lib.ego_v3_eval_energy_v4(
        int(n_sp), len(uv_c),
        uv_c.ctypes.data_as(U),
        q_c.ctypes.data_as(F),
        sv_c.ctypes.data_as(U),
        ec_c.ctypes.data_as(U),
        eh_c.ctypes.data_as(U) if eh_c is not None else C.cast(None, U),
        sb_c.ctypes.data_as(U) if sb_c is not None else C.cast(None, U),
        es_c.ctypes.data_as(F) if es_c is not None else C.cast(None, F),
        lbl_c.ctypes.data_as(U),
        float(cfg["lam"]), float(cfg["r0"]), float(cfg["beta"]),
        int(cfg["scale_normalize"]), int(cfg["b_mode"]), int(cfg["area_mode"]),
        int(cfg["a_mode"]), int(cfg["conflict_mode"]),
        int(cfg["calib_mode"]), int(cfg["res_gate"]),
        int(cfg["sp_mode"]), int(cfg["patch_mode"]),
        float(cfg["v_ref"]), float(cfg["a_ref"]), float(cfg["w_ref"]),
        float(cfg["alpha_q"]), float(cfg["alpha_dyn"]), float(cfg["eta_res"]),
        float(cfg["sp_eta"]), float(cfg["sp_tau"]), float(cfg["sp_alpha"]), float(cfg["patch_rho"]),
        out.ctypes.data_as(C.POINTER(C.c_double)),
        err, len(err),
    )
    if rc:
        raise RuntimeError(err.value.decode("utf-8", errors="replace"))
    return {
        "total": float(out[0]),
        "cut": float(out[1]),
        "conflict": float(out[2]),
        "vol": float(out[3]),
    }


def solve_graph(
    n_sp: int,
    sp_vol: np.ndarray,
    uv: np.ndarray,
    q: np.ndarray,
    edge_contact: np.ndarray,
    *,
    raw_cost: Optional[np.ndarray] = None,
    edge_hist: Optional[np.ndarray] = None,
    sp_box: Optional[np.ndarray] = None,
    edge_sheet: Optional[np.ndarray] = None,
    params: Optional[Dict[str, Any]] = None,
    lib_path: Optional[Path] = None,
    **overrides: Any,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run the full EGO solver (DMRC -> Pre-BBA -> Conflict-Gated Merging/QPBO -> Post-BBA)."""
    cfg = load_default_config() if params is None else dict(params)
    cfg.update(overrides)
    lib = load_native_lib(str(lib_path) if lib_path else None)

    U = C.POINTER(C.c_uint32)
    F = C.POINTER(C.c_float)
    UP64 = C.POINTER(C.c_uint64)

    uv_c = np.ascontiguousarray(uv, dtype=np.uint32).reshape(-1, 2)
    q_c = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
    rc_c = np.ascontiguousarray(make_raw_cost(q_c) if raw_cost is None else raw_cost, dtype=np.float32).reshape(-1)
    sv_c = np.ascontiguousarray(sp_vol, dtype=np.uint32).reshape(-1)
    ec_c = np.ascontiguousarray(edge_contact, dtype=np.uint32).reshape(-1)

    eh_c = np.ascontiguousarray(edge_hist, dtype=np.uint32).reshape(-1, HBINS) if edge_hist is not None else None
    sb_c = np.ascontiguousarray(sp_box, dtype=np.uint32).reshape(-1) if sp_box is not None else None
    es_c = np.ascontiguousarray(edge_sheet, dtype=np.float32).reshape(-1) if edge_sheet is not None else None

    out_labels = np.empty(int(n_sp), dtype=np.uint32)
    out_draft = np.empty(int(n_sp), dtype=np.uint32)
    stats = np.zeros(8, dtype=np.uint64)
    prof_us = np.zeros(12, dtype=np.uint64)
    audit_stats = np.zeros(5, dtype=np.uint64)
    err = C.create_string_buffer(2048)

    rc = lib.ego_v3_solve_v4(
        int(n_sp), len(uv_c),
        uv_c.ctypes.data_as(U),
        rc_c.ctypes.data_as(F),
        q_c.ctypes.data_as(F),
        sv_c.ctypes.data_as(U),
        ec_c.ctypes.data_as(U),
        eh_c.ctypes.data_as(U) if eh_c is not None else C.cast(None, U),
        sb_c.ctypes.data_as(U) if sb_c is not None else C.cast(None, U),
        es_c.ctypes.data_as(F) if es_c is not None else C.cast(None, F),
        float(cfg["lam"]), float(cfg["r0"]), float(cfg["beta"]),
        float(cfg["min_wn_qpbo"]), float(cfg["max_evac_frac"]),
        int(cfg.get("variant", 1)), int(cfg["qpbo_mode"]), int(cfg["init_mode"]),
        int(cfg["allow_fission"]), int(cfg["scale_normalize"]),
        int(cfg["b_mode"]), int(cfg["area_mode"]), int(cfg["prio_mode"]),
        int(cfg["a_mode"]), int(cfg["conflict_mode"]),
        int(cfg["calib_mode"]), int(cfg["dyn_prio"]), int(cfg["a3_guard"]), int(cfg["res_gate"]),
        int(cfg["sp_mode"]), int(cfg["patch_mode"]),
        float(cfg["v_ref"]), float(cfg["a_ref"]), float(cfg["w_ref"]),
        float(cfg["alpha_q"]), float(cfg["alpha_dyn"]), float(cfg["eta_res"]), float(cfg["a3_guard_frac"]),
        float(cfg["sp_eta"]), float(cfg["sp_tau"]), float(cfg["sp_alpha"]), float(cfg["patch_rho"]),
        int(cfg["audit_mode"]), int(cfg["audit_max_comp_sps"]), int(cfg["audit_max_comp_edges"]),
        int(cfg["audit_max_total_edges"]), float(cfg["audit_budget_ms"]),
        out_labels.ctypes.data_as(U),
        out_draft.ctypes.data_as(U),
        stats.ctypes.data_as(UP64),
        prof_us.ctypes.data_as(UP64),
        audit_stats.ctypes.data_as(UP64),
        err, len(err),
    )
    if rc:
        raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    init_mode = int(cfg["init_mode"])
    info: Dict[str, Any] = {
        "n_comp": int(stats[0]),
        "evacs": int(stats[1]),
        "merges": int(stats[2]),
        "draft_ms": float(stats[3]) / 1000.0,
        "ego_total_ms": float(stats[4]) / 1000.0,
        "qpbo_evac_ms": float(stats[5]) / 1000.0,
        "fissions": int(stats[6]),
        "audit_splits": int(stats[7]),
        "prof_ms": {
            "edge_weights": float(prof_us[0]) / 1000.0,
            "draft_prep": float(prof_us[1]) / 1000.0,
            "dmrc_contraction": float(prof_us[2]) / 1000.0,
            "draft_sort_uf": float(prof_us[3]) / 1000.0,
            "adj_init": float(prof_us[4]) / 1000.0,
            "pair_init": float(prof_us[5]) / 1000.0,
            "heap_init": float(prof_us[6]) / 1000.0,
            "heap_loop": float(prof_us[7]) / 1000.0,
            "qpbo": float(prof_us[8]) / 1000.0,
            "merge_apply": float(prof_us[9]) / 1000.0,
            "audit": float(prof_us[10]) / 1000.0,
            "post_heap": float(prof_us[11]) / 1000.0,
        },
        "audit": {
            "cands": int(audit_stats[0]),
            "audited": int(audit_stats[1]),
            "splits": int(audit_stats[2]),
            "nodes_vis": int(audit_stats[3]),
            "edges_vis": int(audit_stats[4]),
        },
        "backend_build": "dmrc_cpu_v1_init16",
        "init_mode": init_mode,
        "dmrc_stats": (
            json.loads(lib.ego_dmrc_last_stats_json())
            if init_mode == 16 and len(uv_c) > 0 else None
        ),
    }
    return out_labels, out_draft, info


def run_bba_plugin(
    n_sp: int,
    sp_vol: np.ndarray,
    uv: np.ndarray,
    q: np.ndarray,
    edge_contact: np.ndarray,
    external_labels: np.ndarray,
    *,
    raw_cost: Optional[np.ndarray] = None,
    edge_hist: Optional[np.ndarray] = None,
    sp_box: Optional[np.ndarray] = None,
    edge_sheet: Optional[np.ndarray] = None,
    params: Optional[Dict[str, Any]] = None,
    lib_path: Optional[Path] = None,
    **overrides: Any,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run single-pass Bounded-Budget Auditing (Algorithm 2) on an external partition."""
    cfg = load_default_config() if params is None else dict(params)
    cfg.update(overrides)
    lib = load_native_lib(str(lib_path) if lib_path else None)
    src = np.ascontiguousarray(external_labels, dtype=np.uint32).reshape(-1)
    if len(src) != int(n_sp):
        raise ValueError(f"external_labels length {len(src)} != n_sp {n_sp}")

    lib.ego_set_audit_seed(src.ctypes.data_as(C.POINTER(C.c_uint32)), int(n_sp))
    try:
        out_labels, _, info = solve_graph(
            n_sp, sp_vol, uv, q, edge_contact,
            raw_cost=raw_cost, edge_hist=edge_hist, sp_box=sp_box, edge_sheet=edge_sheet,
            params=cfg, lib_path=lib_path,
        )
        info["audit_energy_gain"] = float(lib.ego_read_audit_gain())
    finally:
        lib.ego_set_audit_seed(None, 0)
    return out_labels, info
