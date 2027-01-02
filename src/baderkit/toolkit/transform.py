# -*- coding: utf-8 -*-
"""Fast structure and volumetric grid cell transformations (no DFT re-run)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from baderkit.toolkit.grid import Grid
from baderkit.toolkit.structure import Structure


def _clean_float(val: float) -> float:
    f = float(val)
    return 0.0 if abs(f) < 1e-12 else round(f, 6)


def _as_baderkit_structure(struct) -> Structure:
    if isinstance(struct, Structure):
        return struct
    return Structure(
        struct.lattice,
        struct.species_and_occu,
        struct.frac_coords,
        coords_are_cartesian=False,
        to_unit_cell=True,
        site_properties=struct.site_properties,
        charge=getattr(struct, "charge", 0.0),
    )


def _canonical_supercell_matrix(mat: NDArray[np.float64]) -> NDArray[np.int64]:
    P = np.round(mat).astype(np.int64)
    det = int(round(float(np.linalg.det(P.astype(np.float64)))))
    if det == 0:
        raise ValueError("Transformation matrix is singular (determinant is 0).")
    if det < 0:
        P[0] = -P[0]
    return P


def transform_structure_and_grids(
    structure,
    grids: dict[str, Grid] | None = None,
    mode: str = "conventional",
    custom_matrix: list[list[float]] | NDArray | None = None,
    max_total_voxels: int = 4_000_000,
) -> tuple[Any, dict[str, Grid], dict[str, Any]]:
    """
    Transform a crystal structure and resample all attached volumetric grids onto
    the new unit cell preserving Cartesian orientation and electron counts.

    Supported modes:
      - "conventional": primitive -> conventional standard cell
      - "primitive":    conventional -> primitive cell
      - "niggli":       Niggli reduced cell
      - "custom":       user-supplied 3x3 integer transformation matrix
    """
    m = str(mode or "conventional").strip().lower()
    L_orig = np.asarray(structure.lattice.matrix, dtype=np.float64)

    if m == "conventional":
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        sga = SpacegroupAnalyzer(structure)
        conv_to_prim = np.asarray(
            sga.get_conventional_to_primitive_transformation_matrix(), dtype=np.float64
        )
        P = _canonical_supercell_matrix(np.linalg.inv(conv_to_prim))
        new_struct = structure.copy()
        new_struct.make_supercell(P)
        map_frac = P.astype(np.float64)
    elif m == "primitive":
        inv_L_orig = np.linalg.inv(L_orig)
        new_struct = structure.get_primitive_structure()
        L_new = np.asarray(new_struct.lattice.matrix, dtype=np.float64)
        map_frac = L_new @ inv_L_orig
        P = map_frac
    elif m == "niggli":
        inv_L_orig = np.linalg.inv(L_orig)
        new_struct = structure.get_reduced_structure("niggli")
        L_new = np.asarray(new_struct.lattice.matrix, dtype=np.float64)
        map_frac = L_new @ inv_L_orig
        P = map_frac
    elif m == "custom":
        if custom_matrix is None:
            raise ValueError("Provide a 3×3 transformation matrix for custom mode.")
        arr = np.asarray(custom_matrix, dtype=np.float64)
        if arr.shape != (3, 3):
            raise ValueError("Custom transformation matrix must be 3×3.")
        P = _canonical_supercell_matrix(arr)
        new_struct = structure.copy()
        new_struct.make_supercell(P)
        map_frac = P.astype(np.float64)
    else:
        raise ValueError(
            f"Unsupported transform mode '{mode}'. Choose conventional, primitive, niggli, or custom."
        )

    new_struct = _as_baderkit_structure(new_struct)
    vol_orig = float(structure.volume)
    vol_new = float(new_struct.volume)
    vol_ratio = vol_new / max(1e-12, vol_orig)
    L_new = np.asarray(new_struct.lattice.matrix, dtype=np.float64)
    new_lengths = np.linalg.norm(L_new, axis=1)

    new_grids: dict[str, Grid] = {}
    old_shape: list[int] | None = None
    new_shape_out: list[int] | None = None

    if grids:
        # Deduplicate identical Grid objects (e.g. reference_grid is charge_grid)
        seen_ids: dict[int, Grid] = {}
        for role, g in grids.items():
            gid = id(g)
            if gid in seen_ids:
                new_grids[role] = seen_ids[gid]
                continue
            orig_shape = np.asarray(g.shape, dtype=np.int64)
            if old_shape is None:
                old_shape = [int(x) for x in orig_shape]
            orig_sp = np.linalg.norm(np.asarray(g.matrix, dtype=np.float64), axis=1) / (
                orig_shape.astype(np.float64)
            )
            min_sp = float(np.min(orig_sp))
            target_shape = np.clip(
                np.round(new_lengths / max(min_sp, 1e-6)), 8, 240
            ).astype(np.int64)
            total_vox = int(np.prod(target_shape))
            if total_vox > max_total_voxels:
                scale = (max_total_voxels / float(total_vox)) ** (1.0 / 3.0)
                target_shape = np.maximum(
                    8,
                    np.floor(target_shape.astype(np.float64) * scale).astype(np.int64),
                )
            nx, ny, nz = (
                int(target_shape[0]),
                int(target_shape[1]),
                int(target_shape[2]),
            )
            if new_shape_out is None:
                new_shape_out = [nx, ny, nz]

            # Chunk along x-axis to keep temporary coordinate arrays compact
            vals = np.empty((nx, ny, nz), dtype=np.float64)
            v = np.arange(ny, dtype=np.float64) / ny
            w = np.arange(nz, dtype=np.float64) / nz
            vv, ww = np.meshgrid(v, w, indexing="ij")
            slab_chunk = max(1, min(nx, 200_000 // max(1, ny * nz)))
            for x0 in range(0, nx, slab_chunk):
                x1 = min(nx, x0 + slab_chunk)
                u_slab = np.arange(x0, x1, dtype=np.float64) / nx
                uu_s = np.broadcast_to(u_slab[:, None, None], (x1 - x0, ny, nz))
                vv_s = np.broadcast_to(vv[None, :, :], (x1 - x0, ny, nz))
                ww_s = np.broadcast_to(ww[None, :, :], (x1 - x0, ny, nz))
                new_frac = np.stack((uu_s, vv_s, ww_s), axis=-1).reshape(-1, 3)
                orig_frac = (new_frac @ map_frac) % 1.0
                vals[x0:x1] = g.values_at(orig_frac, method="linear").reshape(
                    x1 - x0, ny, nz
                )

            dt = getattr(g, "data_type", None)
            dt_val = str(getattr(dt, "value", dt) or "").lower()
            if dt_val == "charge":
                vals = vals * vol_ratio

            g_new = Grid(
                structure=new_struct.copy(),
                data={"total": np.ascontiguousarray(vals, dtype=np.float64)},
                data_type=dt,
            )
            seen_ids[gid] = g_new
            new_grids[role] = g_new

    info = {
        "mode": m,
        "matrix": [
            [_clean_float(x) for x in row] for row in np.asarray(P, dtype=np.float64)
        ],
        "det": round(float(np.linalg.det(np.asarray(P, dtype=np.float64))), 4),
        "vol_ratio": round(float(vol_ratio), 4),
        "formula": new_struct.composition.reduced_formula,
        "nsites": int(len(new_struct)),
        "old_shape": old_shape,
        "new_shape": new_shape_out,
    }
    return new_struct, new_grids, info
