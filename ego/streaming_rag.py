"""Python ctypes interface for the streaming chunked 3D RAG builder."""
from __future__ import annotations

import ctypes as C
import functools
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .solver import HBINS, make_raw_cost

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STREAM_LIB_PATH = REPO_ROOT / "build" / "libego_stream_rag.so"


def _resolve_stream_lib(lib_path: Optional[Path] = None) -> Path:
    if lib_path is not None:
        return Path(lib_path)
    env_path = os.environ.get("EGO_STREAM_RAG_LIB")
    if env_path:
        return Path(env_path)
    return DEFAULT_STREAM_LIB_PATH


@functools.lru_cache(maxsize=4)
def load_stream_lib(lib_path: Optional[str] = None) -> C.CDLL:
    """Load and bind the compiled C++17 streaming RAG shared library."""
    path = _resolve_stream_lib(Path(lib_path) if lib_path else None)
    if not path.is_file():
        raise FileNotFoundError(
            f"Compiled streaming RAG library not found at {path}. "
            "Run `make` from the repository root first."
        )
    lib = C.CDLL(str(path))
    U = C.POINTER(C.c_uint32)
    F = C.POINTER(C.c_float)

    lib.ego_block_interior_rag.argtypes = [
        C.c_int, C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
        F, U, C.c_uint32, C.c_uint32,
    ]
    lib.ego_block_interior_rag.restype = C.c_void_p

    lib.ego_face_seam_rag.argtypes = [
        C.c_int, C.c_int, C.c_int, C.c_int,
        C.c_int, C.c_int, C.c_int, C.c_int,
        F, U, U,
    ]
    lib.ego_face_seam_rag.restype = C.c_void_p

    lib.ego_stream_res_m.argtypes = [C.c_void_p]
    lib.ego_stream_res_m.restype = C.c_size_t
    lib.ego_stream_res_uv.argtypes = [C.c_void_p]
    lib.ego_stream_res_uv.restype = U
    lib.ego_stream_res_contact.argtypes = [C.c_void_p]
    lib.ego_stream_res_contact.restype = U
    lib.ego_stream_res_hist.argtypes = [C.c_void_p]
    lib.ego_stream_res_hist.restype = U
    lib.ego_stream_res_sheet.argtypes = [C.c_void_p]
    lib.ego_stream_res_sheet.restype = F
    lib.ego_stream_res_x0.argtypes = [C.c_void_p]
    lib.ego_stream_res_x0.restype = F
    lib.ego_stream_res_q50.argtypes = [C.c_void_p]
    lib.ego_stream_res_q50.restype = F
    lib.ego_stream_res_sp_vol.argtypes = [C.c_void_p]
    lib.ego_stream_res_sp_vol.restype = U
    lib.ego_stream_res_sp_box.argtypes = [C.c_void_p]
    lib.ego_stream_res_sp_box.restype = U
    lib.ego_stream_res_free.argtypes = [C.c_void_p]
    lib.ego_stream_res_free.restype = None
    return lib


def _extract_stream_result(lib: C.CDLL, handle: int, n_local: int = 0) -> Dict[str, np.ndarray]:
    try:
        m = int(lib.ego_stream_res_m(handle))
        out: Dict[str, np.ndarray] = {
            "uv": (
                np.ctypeslib.as_array(lib.ego_stream_res_uv(handle), shape=(m * 2,)).reshape(m, 2).copy()
                if m else np.zeros((0, 2), np.uint32)
            ),
            "edge_contact": (
                np.ctypeslib.as_array(lib.ego_stream_res_contact(handle), shape=(m,)).copy()
                if m else np.zeros(0, np.uint32)
            ),
            "edge_hist": (
                np.ctypeslib.as_array(lib.ego_stream_res_hist(handle), shape=(m * HBINS,)).reshape(m, HBINS).copy()
                if m else np.zeros((0, HBINS), np.uint32)
            ),
            "edge_sheet": (
                np.ctypeslib.as_array(lib.ego_stream_res_sheet(handle), shape=(m,)).copy()
                if m else np.zeros(0, np.float32)
            ),
            "x0": (
                np.ctypeslib.as_array(lib.ego_stream_res_x0(handle), shape=(m,)).copy()
                if m else np.zeros(0, np.float32)
            ),
            "q": (
                np.ctypeslib.as_array(lib.ego_stream_res_q50(handle), shape=(m,)).copy()
                if m else np.zeros(0, np.float32)
            ),
        }
        if n_local > 0:
            out["sp_vol"] = np.ctypeslib.as_array(lib.ego_stream_res_sp_vol(handle), shape=(n_local,)).copy()
            out["sp_box"] = np.ctypeslib.as_array(lib.ego_stream_res_sp_box(handle), shape=(n_local,)).copy()
        return out
    finally:
        lib.ego_stream_res_free(handle)


def _pad_block_aff(
    boundary_probs: np.ndarray,
    oz: int, oy: int, ox: int,
    bz: int, by: int, bx: int,
    halo: int,
) -> np.ndarray:
    """Slice (3, bz+2*halo, by+2*halo, bx+2*halo) with zero-padding outside global bounds."""
    _, nz, ny, nx = boundary_probs.shape
    pad = np.zeros((3, bz + 2 * halo, by + 2 * halo, bx + 2 * halo), dtype=np.float32)
    z0, z1 = max(0, oz - halo), min(nz, oz + bz + halo)
    y0, y1 = max(0, oy - halo), min(ny, oy + by + halo)
    x0, x1 = max(0, ox - halo), min(nx, ox + bx + halo)
    dz0, dy0, dx0 = z0 - (oz - halo), y0 - (oy - halo), x0 - (ox - halo)
    pad[:, dz0:dz0 + (z1 - z0), dy0:dy0 + (y1 - y0), dx0:dx0 + (x1 - x0)] = (
        boundary_probs[:, z0:z1, y0:y1, x0:x1]
    )
    return np.ascontiguousarray(pad, dtype=np.float32)


def build_streaming_rag(
    boundary_probs: np.ndarray,
    block_superpixels: Dict[Tuple[int, int, int], np.ndarray],
    grid_shape: Tuple[int, int, int],
    block_size: Tuple[int, int, int],
    *,
    halo: int = 2,
    lib_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble a full-volume RAG by streaming per-block interior and cross-block seam passes.

    Each entry ``block_superpixels[(bz, by, bx)]`` contains block-local superpixel IDs in
    ``[0, n_local - 1]``. Global superpixel IDs are assigned sequentially across blocks so
    interior and seam edge sets are disjoint by construction, matching monolithic construction
    bit-for-bit (Section 5.3 and Supplement Section S2.2).
    """
    if halo < 2:
        raise ValueError("Tangential sheet sampling requires halo >= 2")
    lib = load_stream_lib(str(lib_path) if lib_path else None)
    b_all = np.ascontiguousarray(boundary_probs[:3], dtype=np.float32)
    _, nz, ny, nx = b_all.shape
    gz, gy, gx = grid_shape
    bz, by, bx = block_size

    sv_parts: List[np.ndarray] = []
    sb_parts: List[np.ndarray] = []
    edge_parts: List[Dict[str, np.ndarray]] = []
    seam_flags: List[np.ndarray] = []
    faces: Dict[Tuple[int, int, int], Dict[str, np.ndarray]] = {}
    global_sp_blocks: Dict[Tuple[int, int, int], np.ndarray] = {}

    offset = 0
    for iz in range(gz):
        for iy in range(gy):
            for ix in range(gx):
                sp_loc = np.ascontiguousarray(block_superpixels[(iz, iy, ix)], dtype=np.uint32)
                cz, cy, cx = sp_loc.shape
                oz, oy, ox = iz * bz, iy * by, ix * bx
                n_loc = int(sp_loc.max()) + 1 if sp_loc.size else 0
                aff_pad = _pad_block_aff(b_all, oz, oy, ox, cz, cy, cx, halo)

                h = lib.ego_block_interior_rag(
                    int(cz), int(cy), int(cx), int(halo),
                    int(oz), int(oy), int(ox), int(nz), int(ny), int(nx),
                    aff_pad.ctypes.data_as(C.POINTER(C.c_float)),
                    sp_loc.ctypes.data_as(C.POINTER(C.c_uint32)),
                    int(n_loc), int(offset),
                )
                r = _extract_stream_result(lib, h, n_loc)
                sv_parts.append(r["sp_vol"])
                sb_parts.append(r["sp_box"])
                edge_parts.append(r)
                seam_flags.append(np.zeros(len(r["edge_contact"]), dtype=bool))

                sp_glob = sp_loc + np.uint32(offset)
                global_sp_blocks[(iz, iy, ix)] = sp_glob
                faces[(iz, iy, ix)] = {
                    "sp_z0": np.ascontiguousarray(sp_glob[0, :, :]),
                    "sp_z1": np.ascontiguousarray(sp_glob[-1, :, :]),
                    "sp_y0": np.ascontiguousarray(sp_glob[:, 0, :]),
                    "sp_y1": np.ascontiguousarray(sp_glob[:, -1, :]),
                    "sp_x0": np.ascontiguousarray(sp_glob[:, :, 0]),
                    "sp_x1": np.ascontiguousarray(sp_glob[:, :, -1]),
                    "aff_z0": np.ascontiguousarray(aff_pad[0, halo, :, :]),
                    "aff_y0": np.ascontiguousarray(aff_pad[1, :, halo, :]),
                    "aff_x0": np.ascontiguousarray(aff_pad[2, :, :, halo]),
                    "shape": (cz, cy, cx),
                }
                offset += n_loc

    # Cross-block face-seam passes along Z, Y, X
    for iz in range(gz):
        for iy in range(gy):
            for ix in range(gx):
                oz, oy, ox = iz * bz, iy * by, ix * bx
                cur = faces[(iz, iy, ix)]
                cz, cy, cx = cur["shape"]
                if iz > 0:
                    prev = faces[(iz - 1, iy, ix)]
                    h = lib.ego_face_seam_rag(
                        0, int(cy), int(cx), int(halo), int(oy), int(ox), int(ny), int(nx),
                        cur["aff_z0"].ctypes.data_as(C.POINTER(C.c_float)),
                        cur["sp_z0"].ctypes.data_as(C.POINTER(C.c_uint32)),
                        prev["sp_z1"].ctypes.data_as(C.POINTER(C.c_uint32)),
                    )
                    r = _extract_stream_result(lib, h)
                    edge_parts.append(r)
                    seam_flags.append(np.ones(len(r["edge_contact"]), dtype=bool))
                if iy > 0:
                    prev = faces[(iz, iy - 1, ix)]
                    h = lib.ego_face_seam_rag(
                        1, int(cz), int(cx), int(halo), int(oz), int(ox), int(nz), int(nx),
                        cur["aff_y0"].ctypes.data_as(C.POINTER(C.c_float)),
                        cur["sp_y0"].ctypes.data_as(C.POINTER(C.c_uint32)),
                        prev["sp_y1"].ctypes.data_as(C.POINTER(C.c_uint32)),
                    )
                    r = _extract_stream_result(lib, h)
                    edge_parts.append(r)
                    seam_flags.append(np.ones(len(r["edge_contact"]), dtype=bool))
                if ix > 0:
                    prev = faces[(iz, iy, ix - 1)]
                    h = lib.ego_face_seam_rag(
                        2, int(cz), int(cy), int(halo), int(oz), int(oy), int(nz), int(ny),
                        cur["aff_x0"].ctypes.data_as(C.POINTER(C.c_float)),
                        cur["sp_x0"].ctypes.data_as(C.POINTER(C.c_uint32)),
                        prev["sp_x1"].ctypes.data_as(C.POINTER(C.c_uint32)),
                    )
                    r = _extract_stream_result(lib, h)
                    edge_parts.append(r)
                    seam_flags.append(np.ones(len(r["edge_contact"]), dtype=bool))

    sp_vol = np.concatenate(sv_parts) if sv_parts else np.zeros(0, np.uint32)
    sp_box = np.concatenate(sb_parts) if sb_parts else np.zeros(0, np.uint32)
    uv = np.concatenate([p["uv"] for p in edge_parts], axis=0)
    contact = np.concatenate([p["edge_contact"] for p in edge_parts], axis=0)
    hist = np.concatenate([p["edge_hist"] for p in edge_parts], axis=0)
    sheet = np.concatenate([p["edge_sheet"] for p in edge_parts], axis=0)
    x0 = np.concatenate([p["x0"] for p in edge_parts], axis=0)
    q = np.concatenate([p["q"] for p in edge_parts], axis=0)
    is_seam = np.concatenate(seam_flags, axis=0)

    keys = (uv[:, 0].astype(np.uint64) << np.uint64(32)) | uv[:, 1].astype(np.uint64)
    order = np.argsort(keys)
    uv = uv[order]
    contact = contact[order]
    hist = hist[order]
    sheet = sheet[order]
    x0 = x0[order]
    q = q[order]
    is_seam = is_seam[order]

    return {
        "n_sp": int(offset),
        "sp_vol": sp_vol,
        "sp_box": sp_box,
        "uv": uv,
        "edge_contact": contact,
        "edge_hist": hist,
        "edge_sheet": sheet,
        "x0": x0,
        "q": q,
        "raw_cost": make_raw_cost(q),
        "seam_mask": is_seam,
        "global_sp_blocks": global_sp_blocks,
    }
