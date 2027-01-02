# -*- coding: utf-8 -*-
"""Backend-agnostic geometry builders and binary mesh buffer format."""

from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from baderkit.plotting.base.defaults import ATOM_COLORS, CRIT_COLORS
from baderkit.plotting.scene.marching_cubes import (
    extract_basin_boundary_surface,
    extract_isosurface,
)
from baderkit.plotting.scene.state import (
    AtomStyle,
    BondStyle,
    PolyhedraStyle,
    SupercellBounds,
)

_MESH_MAGIC = b"BKMB"
_MESH_VERSION = 1


@dataclass
class MeshBuffer:
    """Compact indexed triangle mesh suitable for zero-copy WebGL2 streaming."""

    vertices: NDArray[np.float32]  # (N, 3)
    normals: NDArray[np.float32]  # (N, 3)
    indices: NDArray[np.uint32]  # (M,)
    scalars: NDArray[np.float32] | None = None  # (N,)

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32).reshape(
            -1, 3
        )
        self.normals = np.ascontiguousarray(self.normals, dtype=np.float32).reshape(
            -1, 3
        )
        self.indices = np.ascontiguousarray(self.indices, dtype=np.uint32).ravel()
        if self.scalars is not None:
            self.scalars = np.ascontiguousarray(self.scalars, dtype=np.float32).ravel()

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.indices.size // 3)

    def to_binary(self) -> bytes:
        """
        Encode as little-endian binary packet:
          [0..4]   magic b"BKMB"
          [4..8]   uint32 version (1)
          [8..12]  uint32 n_vertices
          [12..16] uint32 n_indices
          [16..20] uint32 flags (bit 0 = has_scalars)
          payload: vertices float32, normals float32, indices uint32, [scalars float32]
        """
        flags = 1 if self.scalars is not None else 0
        header = struct.pack(
            "<4sIIII",
            _MESH_MAGIC,
            _MESH_VERSION,
            self.n_vertices,
            int(self.indices.size),
            flags,
        )
        parts = [
            header,
            self.vertices.astype("<f4", copy=False).tobytes(),
            self.normals.astype("<f4", copy=False).tobytes(),
            self.indices.astype("<u4", copy=False).tobytes(),
        ]
        if self.scalars is not None:
            parts.append(self.scalars.astype("<f4", copy=False).tobytes())
        return b"".join(parts)

    @classmethod
    def from_binary(cls, data: bytes) -> "MeshBuffer":
        if len(data) < 20:
            raise ValueError("MeshBuffer binary payload too short")
        magic, version, n_verts, n_indices, flags = struct.unpack_from(
            "<4sIIII", data, 0
        )
        if magic != _MESH_MAGIC or version != _MESH_VERSION:
            raise ValueError(f"Unsupported MeshBuffer header: {magic!r} v{version}")
        offset = 20
        v_bytes = n_verts * 3 * 4
        vertices = (
            np.frombuffer(data, dtype="<f4", count=n_verts * 3, offset=offset)
            .reshape(n_verts, 3)
            .copy()
        )
        offset += v_bytes
        normals = (
            np.frombuffer(data, dtype="<f4", count=n_verts * 3, offset=offset)
            .reshape(n_verts, 3)
            .copy()
        )
        offset += v_bytes
        i_bytes = n_indices * 4
        indices = np.frombuffer(
            data, dtype="<u4", count=n_indices, offset=offset
        ).copy()
        offset += i_bytes
        scalars = None
        if flags & 1:
            scalars = np.frombuffer(
                data, dtype="<f4", count=n_verts, offset=offset
            ).copy()
        return cls(vertices=vertices, normals=normals, indices=indices, scalars=scalars)

    @classmethod
    def empty(cls) -> "MeshBuffer":
        return cls(
            vertices=np.empty((0, 3), dtype=np.float32),
            normals=np.empty((0, 3), dtype=np.float32),
            indices=np.empty(0, dtype=np.uint32),
        )


def _rgb_hex(rgb_or_hex) -> str:
    if isinstance(rgb_or_hex, str):
        return rgb_or_hex
    r, g, b = rgb_or_hex[:3]
    if max(r, g, b) <= 1.0:
        r, g, b = int(round(r * 255)), int(round(g * 255)), int(round(b * 255))
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


_COVALENT_RADIUS_MAP: dict[str, float] | None = None


def _get_covalent_radius(symbol: str) -> float:
    global _COVALENT_RADIUS_MAP
    if _COVALENT_RADIUS_MAP is None:
        try:
            from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

            _COVALENT_RADIUS_MAP = {
                k: float(v) for k, v in CovalentRadius.radius.items()
            }
        except Exception:
            _COVALENT_RADIUS_MAP = {}
    return _COVALENT_RADIUS_MAP.get(symbol, 1.0)


def _is_bounds_expanded(bounds: SupercellBounds | None) -> bool:
    if bounds is None:
        return False
    return not (
        abs(float(bounds.a_min)) < 1e-6
        and abs(float(bounds.a_max) - 1.0) < 1e-6
        and abs(float(bounds.b_min)) < 1e-6
        and abs(float(bounds.b_max) - 1.0) < 1e-6
        and abs(float(bounds.c_min)) < 1e-6
        and abs(float(bounds.c_max) - 1.0) < 1e-6
    )


def _iter_cell_shifts(bounds: SupercellBounds | None) -> list[tuple[int, int, int]]:
    if bounds is None or not _is_bounds_expanded(bounds):
        return [(0, 0, 0)]
    ia_lo = int(np.floor(float(bounds.a_min) + 1e-6))
    ia_hi = int(np.ceil(float(bounds.a_max) - 1e-6))
    ib_lo = int(np.floor(float(bounds.b_min) + 1e-6))
    ib_hi = int(np.ceil(float(bounds.b_max) - 1e-6))
    ic_lo = int(np.floor(float(bounds.c_min) + 1e-6))
    ic_hi = int(np.ceil(float(bounds.c_max) - 1e-6))
    shifts = [
        (ia, ib, ic)
        for ia in range(ia_lo, max(ia_lo + 1, ia_hi))
        for ib in range(ib_lo, max(ib_lo + 1, ib_hi))
        for ic in range(ic_lo, max(ic_lo + 1, ic_hi))
    ]
    return shifts or [(0, 0, 0)]


def _in_frac_bounds(
    fc: NDArray[np.float64], bounds: SupercellBounds, eps: float = 1e-4
) -> bool:
    return (
        bounds.a_min - eps <= fc[0] <= bounds.a_max + eps
        and bounds.b_min - eps <= fc[1] <= bounds.b_max + eps
        and bounds.c_min - eps <= fc[2] <= bounds.c_max + eps
    )


def build_atoms_and_bonds(
    structure,
    atom_style: AtomStyle | None = None,
    bond_style: BondStyle | None = None,
    bounds: SupercellBounds | None = None,
    polyhedra_style: PolyhedraStyle | None = None,
) -> dict[str, Any]:
    """
    Build JSON-ready instanced atom, bond, lattice wireframe, and optional
    coordination polyhedra data for a crystal structure.
    """
    atom_style = atom_style or AtomStyle()
    bond_style = bond_style or BondStyle()
    bounds = bounds or SupercellBounds()
    polyhedra_style = polyhedra_style or PolyhedraStyle()

    unit_bounds = SupercellBounds()
    atom_bounds = bounds if bounds.repeat_atoms else unit_bounds
    bond_bounds = bounds if bounds.repeat_bonds else unit_bounds
    poly_bounds = bounds if bounds.repeat_polyhedra else unit_bounds
    cell_bounds = bounds if bounds.repeat_lattice else unit_bounds

    lattice = np.asarray(structure.lattice.matrix, dtype=np.float64)
    visible_set = (
        set(atom_style.visible_atoms)
        if atom_style.visible_atoms is not None
        else set(range(len(structure)))
    )

    def _collect_atoms(b: SupercellBounds) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if atom_style.wrap_atoms:
            i_r = range(int(np.floor(b.a_min)) - 1, int(np.ceil(b.a_max)) + 1)
            j_r = range(int(np.floor(b.b_min)) - 1, int(np.ceil(b.b_max)) + 1)
            k_r = range(int(np.floor(b.c_min)) - 1, int(np.ceil(b.c_max)) + 1)
            shifts = list(itertools.product(i_r, j_r, k_r))
        else:
            shifts = [(0, 0, 0)]
        for idx, site in enumerate(structure):
            if idx not in visible_set:
                continue
            symbol = site.specie.symbol
            default_col = _rgb_hex(ATOM_COLORS.get(symbol, (0.8, 0.8, 0.8)))
            try:
                default_r = float(site.specie.atomic_radius or 1.0)
            except Exception:
                default_r = 1.0
            base_color = atom_style.color_overrides.get(
                str(idx),
                atom_style.color_overrides.get(symbol, default_col),
            )
            radius = float(
                atom_style.radius_overrides.get(
                    str(idx), atom_style.radius_overrides.get(symbol, default_r)
                )
            )
            base_frac = (
                np.mod(site.frac_coords, 1.0)
                if atom_style.wrap_atoms
                else site.frac_coords
            )
            for sa, sb, sc in shifts:
                fc = base_frac + np.array([sa, sb, sc], dtype=np.float64)
                if atom_style.wrap_atoms and not _in_frac_bounds(fc, b):
                    continue
                cart = fc @ lattice
                out.append(
                    {
                        "site_index": idx,
                        "label": getattr(site, "label", f"{symbol}{idx}"),
                        "species": symbol,
                        "frac": [float(fc[0]), float(fc[1]), float(fc[2])],
                        "position": [float(cart[0]), float(cart[1]), float(cart[2])],
                        "radius": float(radius * atom_style.radii_scale),
                        "color": base_color,
                        "cov_radius": _get_covalent_radius(symbol),
                    }
                )
        return out

    species_defaults: dict[str, dict[str, Any]] = {}
    for site in structure:
        symbol = site.specie.symbol
        if symbol not in species_defaults:
            default_col = _rgb_hex(ATOM_COLORS.get(symbol, (0.8, 0.8, 0.8)))
            try:
                default_r = float(site.specie.atomic_radius or 1.0)
            except Exception:
                default_r = 1.0
            species_defaults[symbol] = {
                "species": symbol,
                "default_color": default_col,
                "default_radius": default_r,
                "color": atom_style.color_overrides.get(symbol, default_col),
                "radius": float(atom_style.radius_overrides.get(symbol, default_r)),
            }

    atoms_out = _collect_atoms(atom_bounds)
    bond_atoms = (
        atoms_out if bond_bounds is atom_bounds else _collect_atoms(bond_bounds)
    )
    poly_atoms = (
        atoms_out
        if poly_bounds is atom_bounds
        else (bond_atoms if poly_bounds is bond_bounds else _collect_atoms(poly_bounds))
    )

    bonds_out = []
    if bond_style.show and len(bond_atoms) >= 2:
        positions = np.array([a["position"] for a in bond_atoms], dtype=np.float64)
        cov_r = np.array([a["cov_radius"] for a in bond_atoms], dtype=np.float64)
        diff = positions[:, None, :] - positions[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        cutoffs = bond_style.cutoff_scale * (cov_r[:, None] + cov_r[None, :])
        ii, jj = np.where(np.triu((dists > 1e-4) & (dists <= cutoffs), k=1))
        for i, j in zip(ii, jj):
            a0, a1 = bond_atoms[i], bond_atoms[j]
            bonds_out.append(
                {
                    "p1": a0["position"],
                    "p2": a1["position"],
                    "color1": bond_style.color or a0["color"],
                    "color2": bond_style.color or a1["color"],
                    "radius": float(bond_style.radius),
                    "length": float(dists[i, j]),
                }
            )

    # Unit cell wireframe segments for primary cell + any expanded repeat cells
    base_corners = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )
    edge_pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    seen_edges: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    lattice_edges = []
    for ia, ib, ic in _iter_cell_shifts(cell_bounds):
        sh = np.array([ia, ib, ic], dtype=np.float64)
        cart_c = (base_corners + sh[None, :]) @ lattice
        for e0, e1 in edge_pairs:
            k0 = (
                int(ia + base_corners[e0, 0]),
                int(ib + base_corners[e0, 1]),
                int(ic + base_corners[e0, 2]),
            )
            k1 = (
                int(ia + base_corners[e1, 0]),
                int(ib + base_corners[e1, 1]),
                int(ic + base_corners[e1, 2]),
            )
            ek = (k0, k1) if k0 < k1 else (k1, k0)
            if ek in seen_edges:
                continue
            seen_edges.add(ek)
            lattice_edges.append([cart_c[e0].tolist(), cart_c[e1].tolist()])

    polyhedra_out = []
    if polyhedra_style.show and poly_atoms:
        polyhedra_out = build_polyhedra(structure, poly_atoms, polyhedra_style)

    # Strip internal cov_radius field from API payload
    for a in atoms_out:
        a.pop("cov_radius", None)

    center_frac = np.array(
        [
            0.5 * (bounds.a_min + bounds.a_max),
            0.5 * (bounds.b_min + bounds.b_max),
            0.5 * (bounds.c_min + bounds.c_max),
        ],
        dtype=np.float64,
    )
    return {
        "lattice": lattice.tolist(),
        "lattice_edges": lattice_edges,
        "atoms": atoms_out if atom_style.show else [],
        "species_defaults": list(species_defaults.values()),
        "bonds": bonds_out,
        "polyhedra": polyhedra_out,
        "center": (center_frac @ lattice).tolist(),
    }


def build_polyhedra(
    structure,
    atoms_out: list[dict[str, Any]],
    polyhedra_style: PolyhedraStyle,
) -> list[dict[str, Any]]:
    """
    Build periodic convex-hull coordination polyhedra around visible atoms.
    Uses `structure.get_neighbors` so small primitive cells (e.g., Ca2N) produce
    complete coordination octahedra across periodic boundaries.
    """
    from scipy.spatial import ConvexHull

    allowed = (
        set(polyhedra_style.center_species) if polyhedra_style.center_species else None
    )
    all_cov = {
        site.specie.symbol: _get_covalent_radius(site.specie.symbol)
        for site in structure
    }
    max_cov = max(all_cov.values()) if all_cov else 1.5
    max_search_r = float(polyhedra_style.cutoff_scale) * (2.0 * max_cov) + 0.5

    result = []
    for atom in atoms_out:
        sym = atom["species"]
        if allowed is not None and sym not in allowed:
            continue
        site = structure[atom["site_index"]]
        center_cart = np.asarray(atom["position"], dtype=np.float64)
        site_cart = np.asarray(site.coords, dtype=np.float64)
        shift_vec = center_cart - site_cart
        cov_c = all_cov.get(sym, 1.0)

        neigh_pts = []
        for neigh in structure.get_neighbors(site, max_search_r):
            dist = float(neigh.nn_distance)
            if dist <= 1e-4:
                continue
            cov_n = all_cov.get(neigh.specie.symbol, 1.0)
            if dist <= float(polyhedra_style.cutoff_scale) * (cov_c + cov_n):
                neigh_pts.append(np.asarray(neigh.coords, dtype=np.float64) + shift_vec)

        if len(neigh_pts) < 4:
            continue
        pts = np.asarray(neigh_pts, dtype=np.float64)
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        # Ensure outward triangle winding relative to the center atom
        faces = []
        for simplex in hull.simplices:
            i0, i1, i2 = int(simplex[0]), int(simplex[1]), int(simplex[2])
            v0, v1, v2 = pts[i0], pts[i1], pts[i2]
            fn = np.cross(v1 - v0, v2 - v0)
            centroid = (v0 + v1 + v2) / 3.0 - center_cart
            if float(np.dot(fn, centroid)) < 0.0:
                faces.append([i0, i2, i1])
            else:
                faces.append([i0, i1, i2])
        result.append(
            {
                "site_index": atom["site_index"],
                "species": sym,
                "color": atom["color"],
                "opacity": float(polyhedra_style.opacity),
                "vertices": pts.tolist(),
                "faces": faces,
            }
        )
    return result


def build_isosurface(
    grid,
    iso_value: float,
    mask: NDArray[np.bool_] | None = None,
    smooth: bool = True,
    smooth_iterations: int = 20,
    cap_boundary: bool = False,
    downsample: int = 1,
    upsample: int = 1,
    scalar_grid=None,
    include_cap_scalars: bool = False,
    include_surface: bool = True,
    bounds: SupercellBounds | None = None,
) -> MeshBuffer:
    """
    Build a MeshBuffer for `grid` at `iso_value`, optionally restricted to a
    boolean basin `mask` using an ROI bounding-box crop (fast & low memory) or
    tiled periodically across VESTA-style fractional `bounds`.
    """
    use_cap = bool(cap_boundary)
    if not include_surface and not use_cap:
        return MeshBuffer.empty()

    data = np.asarray(grid.total, dtype=np.float64)
    lattice = np.asarray(grid.matrix, dtype=np.float64)
    full_shape = tuple(int(x) for x in data.shape)
    origin = (0, 0, 0)
    periodic_pad = mask is None
    box_frac_bounds: tuple[float, float, float, float, float, float] | None = None

    if mask is not None:
        mask_arr = np.asarray(mask, dtype=np.bool_)
        if not np.any(mask_arr):
            return MeshBuffer.empty()
        nx, ny, nz = full_shape
        base_ox, base_oy, base_oz = 0, 0, 0
        if (
            bounds is not None
            and bounds.repeat_isosurface
            and _is_bounds_expanded(bounds)
        ):
            fa0, fa1 = float(bounds.a_min), float(bounds.a_max)
            fb0, fb1 = float(bounds.b_min), float(bounds.b_max)
            fc0, fc1 = float(bounds.c_min), float(bounds.c_max)
            ix0, ix1 = int(np.floor(fa0 * nx)), int(np.ceil(fa1 * nx))
            iy0, iy1 = int(np.floor(fb0 * ny)), int(np.ceil(fb1 * ny))
            iz0, iz1 = int(np.floor(fc0 * nz)), int(np.ceil(fc1 * nz))
            if ix1 <= ix0:
                ix1 = ix0 + 1
            if iy1 <= iy0:
                iy1 = iy0 + 1
            if iz1 <= iz0:
                iz1 = iz0 + 1
            len_x, len_y, len_z = (ix1 - ix0 + 1), (iy1 - iy0 + 1), (iz1 - iz0 + 1)
            total_exp = len_x * len_y * len_z
            auto_step = 1
            if total_exp > 2_000_000:
                auto_step = max(2, int(np.ceil((total_exp / 1_500_000) ** (1.0 / 3.0))))
            if auto_step > 1:
                tx = np.arange(ix0, ix1 + 1, auto_step) % nx
                ty = np.arange(iy0, iy1 + 1, auto_step) % ny
                tz = np.arange(iz0, iz1 + 1, auto_step) % nz
                data = data[np.ix_(tx, ty, tz)]
                mask_arr = mask_arr[np.ix_(tx, ty, tz)]
                full_shape = (
                    max(2, (nx + auto_step - 1) // auto_step),
                    max(2, (ny + auto_step - 1) // auto_step),
                    max(2, (nz + auto_step - 1) // auto_step),
                )
                base_ox, base_oy, base_oz = (
                    ix0 // auto_step,
                    iy0 // auto_step,
                    iz0 // auto_step,
                )
                downsample = 1
                nx_s, ny_s, nz_s = full_shape
                box_frac_bounds = (
                    base_ox / nx_s,
                    (base_ox + data.shape[0] - 1) / nx_s,
                    base_oy / ny_s,
                    (base_oy + data.shape[1] - 1) / ny_s,
                    base_oz / nz_s,
                    (base_oz + data.shape[2] - 1) / nz_s,
                )
            else:
                tx = np.arange(ix0, ix1 + 1) % nx
                ty = np.arange(iy0, iy1 + 1) % ny
                tz = np.arange(iz0, iz1 + 1) % nz
                data = data[np.ix_(tx, ty, tz)]
                mask_arr = mask_arr[np.ix_(tx, ty, tz)]
                base_ox, base_oy, base_oz = ix0, iy0, iz0
                box_frac_bounds = (
                    ix0 / nx,
                    ix1 / nx,
                    iy0 / ny,
                    iy1 / ny,
                    iz0 / nz,
                    iz1 / nz,
                )
        else:
            # Close periodic [0.0, 1.0]^3 cell so masked basins cap cleanly on +a/+b/+c too
            data = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode="wrap")
            mask_arr = np.pad(mask_arr, ((0, 1), (0, 1), (0, 1)), mode="wrap")

        cur_shape = data.shape
        xs = np.where(mask_arr.any(axis=(1, 2)))[0]
        ys = np.where(mask_arr.any(axis=(0, 2)))[0]
        zs = np.where(mask_arr.any(axis=(0, 1)))[0]
        x0, x1 = max(0, int(xs[0]) - 1), min(cur_shape[0], int(xs[-1]) + 2)
        y0, y1 = max(0, int(ys[0]) - 1), min(cur_shape[1], int(ys[-1]) + 2)
        z0, z1 = max(0, int(zs[0]) - 1), min(cur_shape[2], int(zs[-1]) + 2)
        sub_data = data[x0:x1, y0:y1, z0:z1].copy()
        sub_mask = mask_arr[x0:x1, y0:y1, z0:z1]
        bg = float(iso_value) - 1.0 - max(1.0, float(np.ptp(sub_data)))
        sub_data[~sub_mask] = bg
        data = sub_data
        origin = (base_ox + x0, base_oy + y0, base_oz + z0)
        periodic_pad = False
    elif (
        bounds is not None and bounds.repeat_isosurface and _is_bounds_expanded(bounds)
    ):
        fa0, fa1 = float(bounds.a_min), float(bounds.a_max)
        fb0, fb1 = float(bounds.b_min), float(bounds.b_max)
        fc0, fc1 = float(bounds.c_min), float(bounds.c_max)
        nx, ny, nz = full_shape
        ix0, ix1 = int(np.floor(fa0 * nx)), int(np.ceil(fa1 * nx))
        iy0, iy1 = int(np.floor(fb0 * ny)), int(np.ceil(fb1 * ny))
        iz0, iz1 = int(np.floor(fc0 * nz)), int(np.ceil(fc1 * nz))
        if ix1 <= ix0:
            ix1 = ix0 + 1
        if iy1 <= iy0:
            iy1 = iy0 + 1
        if iz1 <= iz0:
            iz1 = iz0 + 1
        len_x, len_y, len_z = (ix1 - ix0 + 1), (iy1 - iy0 + 1), (iz1 - iz0 + 1)
        total_exp = len_x * len_y * len_z
        auto_step = 1
        if total_exp > 2_000_000:
            auto_step = max(2, int(np.ceil((total_exp / 1_500_000) ** (1.0 / 3.0))))
        if auto_step > 1:
            tx = np.arange(ix0, ix1 + 1, auto_step) % nx
            ty = np.arange(iy0, iy1 + 1, auto_step) % ny
            tz = np.arange(iz0, iz1 + 1, auto_step) % nz
            data = data[np.ix_(tx, ty, tz)]
            full_shape = (
                max(2, (nx + auto_step - 1) // auto_step),
                max(2, (ny + auto_step - 1) // auto_step),
                max(2, (nz + auto_step - 1) // auto_step),
            )
            origin = (ix0 // auto_step, iy0 // auto_step, iz0 // auto_step)
            nx_s, ny_s, nz_s = full_shape
            box_frac_bounds = (
                origin[0] / nx_s,
                (origin[0] + data.shape[0] - 1) / nx_s,
                origin[1] / ny_s,
                (origin[1] + data.shape[1] - 1) / ny_s,
                origin[2] / nz_s,
                (origin[2] + data.shape[2] - 1) / nz_s,
            )
            downsample = 1
        else:
            tx = np.arange(ix0, ix1 + 1) % nx
            ty = np.arange(iy0, iy1 + 1) % ny
            tz = np.arange(iz0, iz1 + 1) % nz
            data = data[np.ix_(tx, ty, tz)]
            origin = (ix0, iy0, iz0)
            box_frac_bounds = (
                ix0 / nx,
                ix1 / nx,
                iy0 / ny,
                iy1 / ny,
                iz0 / nz,
                iz1 / nz,
            )
        periodic_pad = False

    up = max(1, min(int(upsample), 3))
    step = max(1, int(downsample))
    if up > 1 and step == 1:
        from scipy.ndimage import zoom

        data = zoom(data, up, order=1)
        full_shape = tuple(s * up for s in full_shape)
        origin = tuple(o * up for o in origin)
        if box_frac_bounds is not None:
            nx_u, ny_u, nz_u = full_shape
            box_frac_bounds = (
                origin[0] / nx_u,
                (origin[0] + data.shape[0] - 1) / nx_u,
                origin[1] / ny_u,
                (origin[1] + data.shape[1] - 1) / ny_u,
                origin[2] / nz_u,
                (origin[2] + data.shape[2] - 1) / nz_u,
            )
    if step > 1 and min(data.shape) >= step * 4:
        data = data[::step, ::step, ::step]
        full_shape = (
            max(2, (full_shape[0] + step - 1) // step),
            max(2, (full_shape[1] + step - 1) // step),
            max(2, (full_shape[2] + step - 1) // step),
        )
        origin = (origin[0] // step, origin[1] // step, origin[2] // step)
        if box_frac_bounds is not None:
            nx_s, ny_s, nz_s = full_shape
            box_frac_bounds = (
                origin[0] / nx_s,
                (origin[0] + data.shape[0] - 1) / nx_s,
                origin[1] / ny_s,
                (origin[1] + data.shape[1] - 1) / ny_s,
                origin[2] / nz_s,
                (origin[2] + data.shape[2] - 1) / nz_s,
            )

    want_cap_s = bool(include_cap_scalars and use_cap and scalar_grid is None)
    if want_cap_s:
        verts, normals, indices, cap_scalars = extract_isosurface(
            field=data,
            iso_value=float(iso_value),
            lattice=lattice,
            full_shape=full_shape,
            origin=origin,
            periodic_pad=periodic_pad,
            smooth=smooth,
            smooth_iterations=smooth_iterations,
            cap_boundary=use_cap,
            return_cap_scalars=True,
            include_surface=include_surface,
            box_frac_bounds=box_frac_bounds,
        )
    else:
        verts, normals, indices = extract_isosurface(
            field=data,
            iso_value=float(iso_value),
            lattice=lattice,
            full_shape=full_shape,
            origin=origin,
            periodic_pad=periodic_pad,
            smooth=smooth,
            smooth_iterations=smooth_iterations,
            cap_boundary=use_cap,
            include_surface=include_surface,
            box_frac_bounds=box_frac_bounds,
        )
        cap_scalars = None
    if len(verts) == 0:
        return MeshBuffer.empty()

    scalars = cap_scalars
    if scalar_grid is not None:
        inv_lat = np.linalg.inv(lattice)
        frac = (verts.astype(np.float64) @ inv_lat) % 1.0
        s_data = np.asarray(scalar_grid.total, dtype=np.float64)
        idx_f = frac * np.array(s_data.shape, dtype=np.float64)
        ii = np.floor(idx_f[:, 0]).astype(np.int64) % s_data.shape[0]
        jj = np.floor(idx_f[:, 1]).astype(np.int64) % s_data.shape[1]
        kk = np.floor(idx_f[:, 2]).astype(np.int64) % s_data.shape[2]
        scalars = s_data[ii, jj, kk].astype(np.float32)

    return MeshBuffer(
        vertices=verts,
        normals=normals,
        indices=indices,
        scalars=scalars,
    )


def _smooth_label_field_2d(label_2d: NDArray, res: int) -> NDArray:
    """
    Smooth integer zero-flux basin labels in 2D via per-label Gaussian probability
    filtering + argmax so voxel staircases and tiny speckles become smooth curves.
    """
    uniq = np.unique(label_2d)
    if len(uniq) < 2:
        return label_2d
    try:
        from scipy.ndimage import gaussian_filter

        sigma = max(1.2, float(res) / 75.0)
        probs = np.empty(
            (len(uniq), label_2d.shape[0], label_2d.shape[1]), dtype=np.float32
        )
        for idx, lbl in enumerate(uniq):
            probs[idx] = gaussian_filter(
                (label_2d == lbl).astype(np.float32), sigma=sigma, mode="nearest"
            )
        smoothed = uniq[np.argmax(probs, axis=0)]
        if len(np.unique(smoothed)) >= 2:
            return smoothed
    except Exception:
        pass
    return label_2d


def _chain_and_smooth_segments(
    segs: list[list[float]], iterations: int = 4
) -> tuple[list[list[list[float]]], list[list[float]]]:
    """
    Chain unordered [x0, y0, x1, y1] segments into polylines/closed loops and
    apply endpoint/junction-pinned Laplacian smoothing for crisp vector curves.
    """
    if not segs:
        return [], []
    scale = 100000.0

    def _key(x: float, y: float) -> tuple[int, int]:
        return (int(round(x * scale)), int(round(y * scale)))

    coords: dict[tuple[int, int], list[float]] = {}
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], int]]] = {}
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for x0, y0, x1, y1 in segs:
        k0, k1 = _key(x0, y0), _key(x1, y1)
        if k0 == k1:
            continue
        coords.setdefault(k0, [float(x0), float(y0)])
        coords.setdefault(k1, [float(x1), float(y1)])
        ei = len(edges)
        edges.append((k0, k1))
        adj.setdefault(k0, []).append((k1, ei))
        adj.setdefault(k1, []).append((k0, ei))

    def _is_border(pt: list[float]) -> bool:
        return (
            pt[0] <= 1e-4 or pt[0] >= 1.0 - 1e-4 or pt[1] <= 1e-4 or pt[1] >= 1.0 - 1e-4
        )

    used = [False] * len(edges)
    polylines: list[list[list[float]]] = []

    def _trace(
        start_k: tuple[int, int], first_ei: int, next_k: tuple[int, int]
    ) -> list[list[float]]:
        chain = [coords[start_k][:], coords[next_k][:]]
        used[first_ei] = True
        cur = next_k
        while True:
            if cur == start_k:
                break
            nxt_list = adj.get(cur) or []
            if len(nxt_list) != 2 or _is_border(coords[cur]):
                break
            found = False
            for cand_k, cand_ei in nxt_list:
                if not used[cand_ei]:
                    used[cand_ei] = True
                    chain.append(coords[cand_k][:])
                    cur = cand_k
                    found = True
                    break
            if not found:
                break
        return chain

    # Trace open chains from junctions / endpoints first
    for k, nbs in adj.items():
        if len(nbs) != 2 or _is_border(coords[k]):
            for nb_k, ei in nbs:
                if not used[ei]:
                    polylines.append(_trace(k, ei, nb_k))

    # Trace remaining closed loops
    for ei, (k0, k1) in enumerate(edges):
        if not used[ei]:
            polylines.append(_trace(k0, ei, k1))

    # Laplacian smoothing keeping open endpoints/junctions pinned
    smoothed_polylines: list[list[list[float]]] = []
    smoothed_segs: list[list[float]] = []
    for pl in polylines:
        n = len(pl)
        if n >= 3:
            is_closed = (
                abs(pl[0][0] - pl[-1][0]) < 1e-5 and abs(pl[0][1] - pl[-1][1]) < 1e-5
            )
            pts = [p[:] for p in pl]
            for _ in range(max(0, int(iterations))):
                nxt = [p[:] for p in pts]
                if is_closed and n >= 4:
                    m = n - 1
                    for i in range(m):
                        prev_p = pts[(i - 1) % m]
                        next_p = pts[(i + 1) % m]
                        nxt[i] = [
                            0.5 * pts[i][0] + 0.25 * (prev_p[0] + next_p[0]),
                            0.5 * pts[i][1] + 0.25 * (prev_p[1] + next_p[1]),
                        ]
                    nxt[m] = nxt[0][:]
                else:
                    for i in range(1, n - 1):
                        nxt[i] = [
                            0.5 * pts[i][0] + 0.25 * (pts[i - 1][0] + pts[i + 1][0]),
                            0.5 * pts[i][1] + 0.25 * (pts[i - 1][1] + pts[i + 1][1]),
                        ]
                pts = nxt
            pl = pts
        smoothed_polylines.append(pl)
        for i in range(len(pl) - 1):
            smoothed_segs.append([pl[i][0], pl[i][1], pl[i + 1][0], pl[i + 1][1]])

    return smoothed_polylines, smoothed_segs


def _label_boundary_segments(label_grid: NDArray, res: int) -> list[list[float]]:
    """
    Extract normalized [0..1]x[0..1] zero-flux basin boundary line segments from
    a 2D integer label slice using a 2x2 dual-cell midpoint connector.
    """
    segs: list[list[float]] = []
    inv = 1.0 / max(1, res - 1)
    l00 = label_grid[:-1, :-1]
    l10 = label_grid[:-1, 1:]
    l11 = label_grid[1:, 1:]
    l01 = label_grid[1:, :-1]
    diff_mask = (l00 != l10) | (l10 != l11) | (l11 != l01) | (l01 != l00)
    active = np.argwhere(diff_mask)
    if len(active) > 30_000:
        active = active[:: max(1, len(active) // 30_000)]

    for r, c in active:
        a = int(l00[r, c])
        b = int(l10[r, c])
        d = int(l11[r, c])
        e = int(l01[r, c])
        mids: list[tuple[float, float]] = []
        # Bottom edge (a <-> b)
        if a != b:
            mids.append(((c + 0.5) * inv, r * inv))
        # Right edge (b <-> d)
        if b != d:
            mids.append(((c + 1.0) * inv, (r + 0.5) * inv))
        # Top edge (e <-> d)
        if e != d:
            mids.append(((c + 0.5) * inv, (r + 1.0) * inv))
        # Left edge (a <-> e)
        if a != e:
            mids.append((c * inv, (r + 0.5) * inv))
        if len(mids) == 2:
            segs.append([mids[0][0], mids[0][1], mids[1][0], mids[1][1]])
        elif len(mids) >= 3:
            cx = (c + 0.5) * inv
            cy = (r + 0.5) * inv
            for mx, my in mids:
                segs.append([mx, my, cx, cy])
    return segs


def _project_point_to_slice(
    cart: NDArray[np.float64],
    origin: NDArray[np.float64],
    normal: NDArray[np.float64],
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    u0: float,
    u1: float,
    v0: float,
    v1: float,
) -> tuple[float, float, float]:
    rel = cart - origin
    dist = float(np.dot(rel, normal))
    up = float(np.dot(rel, u))
    vp = float(np.dot(rel, v))
    un = (up - u0) / max(1e-12, u1 - u0)
    vn = (vp - v0) / max(1e-12, v1 - v0)
    return un, vn, dist


def _slice_unit_cell_polygon(
    lattice: NDArray[np.float64],
    origin: NDArray[np.float64],
    normal: NDArray[np.float64],
    u: NDArray[np.float64],
    v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Intersect the plane (origin, normal) with all 12 edges of the unit cell
    [0, 1]^3 and return CCW-sorted polygon vertices as (pts_3d, pts_u, pts_v).
    """
    frac_corners = np.array(
        list(itertools.product([0.0, 1.0], repeat=3)), dtype=np.float64
    )
    # Edge index pairs matching itertools.product([0, 1], repeat=3)
    # (differ in exactly one coordinate)
    edge_pairs = [
        (i, j)
        for i in range(8)
        for j in range(i + 1, 8)
        if np.sum(frac_corners[i] != frac_corners[j]) == 1
    ]
    cart_corners = frac_corners @ lattice
    signed = (cart_corners - origin[None, :]) @ normal
    eps = 1e-9
    pts: list[NDArray[np.float64]] = []
    for i, j in edge_pairs:
        si, sj = float(signed[i]), float(signed[j])
        if abs(si) <= eps and abs(sj) <= eps:
            pts.append(cart_corners[i])
            pts.append(cart_corners[j])
        elif abs(si) <= eps:
            pts.append(cart_corners[i])
        elif abs(sj) <= eps:
            pts.append(cart_corners[j])
        elif (si < 0.0 < sj) or (sj < 0.0 < si):
            t = si / (si - sj)
            pts.append(cart_corners[i] + t * (cart_corners[j] - cart_corners[i]))

    if not pts:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    # Deduplicate points within tolerance
    unique: list[NDArray[np.float64]] = []
    for p in pts:
        if not any(float(np.linalg.norm(p - q)) <= 1e-6 for q in unique):
            unique.append(p)
    arr = np.asarray(unique, dtype=np.float64)
    rel = arr - origin[None, :]
    pu = rel @ u
    pv = rel @ v
    if len(arr) >= 3:
        cu = float(pu.mean())
        cv = float(pv.mean())
        angles = np.arctan2(pv - cv, pu - cu)
        order = np.argsort(angles)
        arr = arr[order]
        pu = pu[order]
        pv = pv[order]
    return arr, pu, pv


def fit_plane_to_points(
    lattice: NDArray[np.float64], cart_points: NDArray[np.float64]
) -> dict[str, Any]:
    """
    Fit the closest rational crystallographic (h, k, l) plane and fractional
    offset (matching `build_slice_plane`'s offset convention) to >= 3 Cartesian
    atomic positions.
    """
    import math

    lat = np.asarray(lattice, dtype=np.float64)
    pts = np.asarray(cart_points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        raise ValueError("Select at least 3 atoms to fit a plane.")

    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, svals, vt = np.linalg.svd(centered, full_matrices=True)
    if len(svals) < 2 or svals[1] < 1e-6:
        # Collinear atoms: cross line direction with least-parallel lattice vector
        line_dir = vt[0]
        best_n = None
        best_norm = -1.0
        for row in lat:
            cr = np.cross(line_dir, row)
            nr = float(np.linalg.norm(cr))
            if nr > best_norm:
                best_norm = nr
                best_n = cr / max(nr, 1e-12)
        normal = best_n if best_n is not None else np.array([0.0, 0.0, 1.0])
    else:
        normal = vt[-1]
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)

    recip = 2.0 * np.pi * np.linalg.inv(lat).T
    # Reciprocal-space coordinates of normal: h_raw = lattice @ normal (up to 2*pi)
    h_raw = lat @ normal
    max_abs = float(np.max(np.abs(h_raw)))
    if max_abs < 1e-12:
        hkl = (0, 0, 1)
        angle_err = 0.0
    else:
        scaled = h_raw / max_abs
        best_hkl = (0, 0, 1)
        best_err = 1e9
        for mult in range(1, 13):
            cand = [int(round(float(x) * mult)) for x in scaled]
            if cand == [0, 0, 0]:
                continue
            g = math.gcd(math.gcd(abs(cand[0]), abs(cand[1])), abs(cand[2]))
            if g > 1:
                cand = [c // g for c in cand]
            cn = cand[0] * recip[0] + cand[1] * recip[1] + cand[2] * recip[2]
            cn_norm = float(np.linalg.norm(cn))
            if cn_norm < 1e-12:
                continue
            cn /= cn_norm
            dot = max(-1.0, min(1.0, abs(float(np.dot(cn, normal)))))
            err = math.degrees(math.acos(dot))
            # Tiny complexity penalty prefers simple low-index planes on ties
            score = err + 0.02 * (abs(cand[0]) + abs(cand[1]) + abs(cand[2]))
            if score < best_err:
                best_err = score
                best_hkl = (cand[0], cand[1], cand[2])
                angle_err = err
        hkl = best_hkl

    # Compute exact fractional offset matching build_slice_plane
    n_hkl = hkl[0] * recip[0] + hkl[1] * recip[1] + hkl[2] * recip[2]
    n_hkl = n_hkl / max(float(np.linalg.norm(n_hkl)), 1e-12)
    cell_corners = (
        np.array(list(itertools.product([0.0, 1.0], repeat=3)), dtype=np.float64) @ lat
    )
    center_cart = np.array([0.5, 0.5, 0.5]) @ lat
    proj_n = (cell_corners - center_cart) @ n_hkl
    d_min, d_max = float(proj_n.min()), float(proj_n.max())
    d_atom = float((centroid - center_cart) @ n_hkl)
    span = d_max - d_min
    offset = 0.5 if span < 1e-12 else max(0.0, min(1.0, (d_atom - d_min) / span))
    max_dist = float(np.max(np.abs((pts - centroid[None, :]) @ n_hkl)))

    return {
        "hkl": [int(hkl[0]), int(hkl[1]), int(hkl[2])],
        "offset": round(float(offset), 6),
        "angle_error_deg": round(float(angle_err), 3),
        "max_dist_ang": round(float(max_dist), 4),
    }


def build_slice_plane(
    grid,
    hkl: tuple[int, int, int] = (0, 0, 1),
    offset: float = 0.5,
    resolution: int = 400,
    contour_levels: int = 0,
    log_contours: bool = False,
    analysis: Any = None,
    include_topology: bool = False,
    plane_tol: float = 0.55,
    clip_to_cell: bool = True,
) -> dict[str, Any]:
    """
    Sample a 2D slice parallel to crystallographic plane (h, k, l) at fractional
    `offset` (0..1) and return grid values, corner positions, contours (linear or
    logarithmic AIM), optional unit-cell clipping polygon, and optional
    topological overlays (zero-flux basin boundaries, in-plane atoms, critical
    points, and bond paths).
    """
    lattice = np.asarray(grid.matrix, dtype=np.float64)
    recip = 2.0 * np.pi * np.linalg.inv(lattice).T
    h, k, l = hkl
    if h == 0 and k == 0 and l == 0:
        h, k, l = 0, 0, 1
    normal = h * recip[0] + k * recip[1] + l * recip[2]
    n_norm = float(np.linalg.norm(normal))
    normal = normal / (n_norm if n_norm > 1e-12 else 1.0)

    # Choose two orthonormal in-plane basis vectors
    ref = (
        np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    # Project unit cell corners onto plane basis to tightly bound the slice
    cell_corners = (
        np.array(list(itertools.product([0.0, 1.0], repeat=3)), dtype=np.float64)
        @ lattice
    )
    center_cart = np.array([0.5, 0.5, 0.5]) @ lattice
    proj_n = (cell_corners - center_cart) @ normal
    d_min, d_max = float(proj_n.min()), float(proj_n.max())
    d = d_min + float(offset) * (d_max - d_min)
    origin = center_cart + d * normal

    poly_3d, poly_u, poly_v = _slice_unit_cell_polygon(lattice, origin, normal, u, v)
    use_clip = bool(clip_to_cell and len(poly_3d) >= 3)
    if use_clip:
        raw_u0, raw_u1 = float(poly_u.min()), float(poly_u.max())
        raw_v0, raw_v1 = float(poly_v.min()), float(poly_v.max())
        pad_u = max(1e-6, (raw_u1 - raw_u0) * 0.01)
        pad_v = max(1e-6, (raw_v1 - raw_v0) * 0.01)
        u0, u1 = raw_u0 - pad_u, raw_u1 + pad_u
        v0, v1 = raw_v0 - pad_v, raw_v1 + pad_v
    else:
        proj_u = (cell_corners - origin) @ u
        proj_v = (cell_corners - origin) @ v
        u0, u1 = float(proj_u.min()), float(proj_u.max())
        v0, v1 = float(proj_v.min()), float(proj_v.max())

    res = max(8, min(int(resolution), 1024))
    us = np.linspace(u0, u1, res)
    vs = np.linspace(v0, v1, res)
    uu, vv = np.meshgrid(us, vs, indexing="xy")
    cart_pts = (
        origin[None, None, :]
        + uu[:, :, None] * u[None, None, :]
        + vv[:, :, None] * v[None, None, :]
    )

    inv_lat = np.linalg.inv(lattice)
    frac_pts = (cart_pts.reshape(-1, 3) @ inv_lat) % 1.0
    values = grid.values_at(frac_pts, method="linear").reshape(res, res)

    corners_3d = [
        (origin + u0 * u + v0 * v).tolist(),
        (origin + u1 * u + v0 * v).tolist(),
        (origin + u1 * u + v1 * v).tolist(),
        (origin + u0 * u + v1 * v).tolist(),
    ]
    clip_polygon_norm: list[list[float]] = []
    clip_polygon_3d: list[list[float]] = []
    if len(poly_3d) >= 3:
        du = max(1e-12, u1 - u0)
        dv = max(1e-12, v1 - v0)
        clip_polygon_norm = [
            [float((pu_i - u0) / du), float((pv_i - v0) / dv)]
            for pu_i, pv_i in zip(poly_u, poly_v)
        ]
        clip_polygon_3d = poly_3d.tolist()

    contours: list[dict[str, Any]] = []
    if contour_levels and contour_levels > 0:
        vmin, vmax = float(values.min()), float(values.max())
        if vmax - vmin > 1e-12:
            if log_contours:
                pos = values[values > 0]
                if pos.size > 0 and vmax > 0:
                    lo = max(float(pos.min()), vmax * 1e-4)
                    hi = max(lo * 1.05, vmax * 0.98)
                    levels = np.geomspace(lo, hi, max(6, int(contour_levels)))
                else:
                    levels = np.linspace(vmin, vmax, contour_levels + 2)[1:-1]
            else:
                levels = np.linspace(vmin, vmax, contour_levels + 2)[1:-1]
            for lv in levels:
                segs = _marching_squares_segments(values, float(lv), res)
                if segs:
                    contours.append({"level": float(lv), "segments": segs})

    out: dict[str, Any] = {
        "hkl": [int(h), int(k), int(l)],
        "offset": float(offset),
        "resolution": res,
        "origin": origin.tolist(),
        "normal": normal.tolist(),
        "u_axis": u.tolist(),
        "v_axis": v.tolist(),
        "u_range": [u0, u1],
        "v_range": [v0, v1],
        "corners": corners_3d,
        "clip_to_cell": bool(clip_to_cell),
        "clip_polygon": clip_polygon_norm,
        "clip_polygon_3d": clip_polygon_3d,
        "values": values.astype(np.float32).tolist(),
        "min": float(values.min()),
        "max": float(values.max()),
        "contours": contours,
        "log_contours": bool(log_contours),
    }

    if include_topology:
        tol = float(max(0.05, plane_tol))
        basin_bounds: list[list[float]] = []
        topo_atoms: list[dict[str, Any]] = []
        topo_cps: list[dict[str, Any]] = []
        bond_paths: list[list[float]] = []

        # 1. Zero-flux basin boundaries from integer label array (smoothed in 2D)
        basin_polylines: list[list[list[float]]] = []
        if analysis is not None:
            labels3d = getattr(analysis, "atom_labels", None)
            if labels3d is None:
                labels3d = getattr(analysis, "maxima_basin_labels", None)
            if labels3d is not None and isinstance(labels3d, np.ndarray):
                l_arr = np.asarray(labels3d)
                if l_arr.ndim == 3:
                    l_shape = np.array(l_arr.shape, dtype=np.float64)
                    idx_f = frac_pts * l_shape
                    ii = np.floor(idx_f[:, 0]).astype(np.int64) % l_arr.shape[0]
                    jj = np.floor(idx_f[:, 1]).astype(np.int64) % l_arr.shape[1]
                    kk = np.floor(idx_f[:, 2]).astype(np.int64) % l_arr.shape[2]
                    label_2d = l_arr[ii, jj, kk].reshape(res, res)
                    smooth_2d = _smooth_label_field_2d(label_2d, res)
                    raw_segs = _label_boundary_segments(smooth_2d, res)
                    basin_polylines, basin_bounds = _chain_and_smooth_segments(
                        raw_segs, iterations=4
                    )

        # 2. In-plane atoms (periodic images within plane_tol)
        shifts = list(itertools.product((-1, 0, 1), repeat=3))
        seen_atoms: set[tuple[int, int, int]] = set()
        for idx, site in enumerate(grid.structure):
            sym = site.specie.symbol
            col = _rgb_hex(ATOM_COLORS.get(sym, (0.3, 0.3, 0.3)))
            bf = np.mod(np.asarray(site.frac_coords, dtype=np.float64), 1.0)
            for sh in shifts:
                cart = (bf + np.array(sh, dtype=np.float64)) @ lattice
                un, vn, dist = _project_point_to_slice(
                    cart, origin, normal, u, v, u0, u1, v0, v1
                )
                if abs(dist) <= tol and -0.02 <= un <= 1.02 and -0.02 <= vn <= 1.02:
                    key = (idx, int(round(un * 200)), int(round(vn * 200)))
                    if key in seen_atoms:
                        continue
                    seen_atoms.add(key)
                    topo_atoms.append(
                        {
                            "u": float(un),
                            "v": float(vn),
                            "species": sym,
                            "label": getattr(site, "label", f"{sym}{idx}"),
                            "color": col,
                            "dist": float(dist),
                        }
                    )

        # 3. In-plane critical points & bond paths
        if analysis is not None:
            specs = [
                ("maxima", "maxima_frac", 3),
                ("saddle2", "saddle2_frac", 2),
                ("saddle1", "saddle1_frac", 1),
                ("minima", "minima_frac", 0),
            ]
            seen_cps: set[tuple[str, int, int]] = set()
            for kind, attr, color_id in specs:
                fracs = getattr(analysis, attr, None)
                if fracs is None:
                    continue
                f_arr = np.asarray(fracs, dtype=np.float64)
                if f_arr.size == 0:
                    continue
                col = _rgb_hex(CRIT_COLORS.get(color_id, "#111111"))
                for f in f_arr:
                    bf = np.mod(f, 1.0)
                    for sh in shifts:
                        cart = (bf + np.array(sh, dtype=np.float64)) @ lattice
                        un, vn, dist = _project_point_to_slice(
                            cart, origin, normal, u, v, u0, u1, v0, v1
                        )
                        if (
                            abs(dist) <= tol
                            and -0.02 <= un <= 1.02
                            and -0.02 <= vn <= 1.02
                        ):
                            ck = (kind, int(round(un * 200)), int(round(vn * 200)))
                            if ck in seen_cps:
                                continue
                            seen_cps.add(ck)
                            topo_cps.append(
                                {
                                    "u": float(un),
                                    "v": float(vn),
                                    "kind": kind,
                                    "color": col,
                                    "dist": float(dist),
                                }
                            )

            mg = getattr(analysis, "morse_graph", None)
            if mg is not None and hasattr(mg, "edges"):
                for (i, j, _), ddict in mg.edges.items():
                    t0 = mg.nodes[i].get("type_idx")
                    t1 = mg.nodes[j].get("type_idx")
                    if {t0, t1} != {2, 3}:
                        continue
                    path_arr = ddict.get("path")
                    if path_arr is not None and len(path_arr) >= 2:
                        pts_f = np.asarray(path_arr, dtype=np.float64)
                        seg_pairs = [
                            (pts_f[idx_p], pts_f[idx_p + 1])
                            for idx_p in range(len(pts_f) - 1)
                        ]
                    else:
                        p0 = ddict.get("p0")
                        p1 = ddict.get("p1")
                        if p0 is None or p1 is None:
                            continue
                        seg_pairs = [
                            (
                                np.asarray(p0, dtype=np.float64),
                                np.asarray(p1, dtype=np.float64),
                            )
                        ]
                    for sh in shifts:
                        sh_v = np.array(sh, dtype=np.float64)
                        for f0, f1 in seg_pairs:
                            c0 = (f0 + sh_v) @ lattice
                            c1 = (f1 + sh_v) @ lattice
                            u_a, v_a, d_a = _project_point_to_slice(
                                c0, origin, normal, u, v, u0, u1, v0, v1
                            )
                            u_b, v_b, d_b = _project_point_to_slice(
                                c1, origin, normal, u, v, u0, u1, v0, v1
                            )
                            if (
                                abs(d_a) <= tol
                                and abs(d_b) <= tol
                                and max(u_a, u_b) >= -0.02
                                and min(u_a, u_b) <= 1.02
                                and max(v_a, v_b) >= -0.02
                                and min(v_a, v_b) <= 1.02
                            ):
                                bond_paths.append(
                                    [float(u_a), float(v_a), float(u_b), float(v_b)]
                                )

        out["topology"] = {
            "basin_boundaries": basin_bounds,
            "basin_polylines": basin_polylines,
            "atoms": topo_atoms,
            "critical_points": topo_cps,
            "bond_paths": bond_paths,
        }

    return out


def _marching_squares_segments(
    values: NDArray[np.float64], level: float, res: int
) -> list[list[float]]:
    """Normalized [0..1]x[0..1] marching-squares contour segments for a 2D slice."""
    segs: list[list[float]] = []
    inv = 1.0 / (res - 1)
    v00 = values[:-1, :-1]
    v10 = values[:-1, 1:]
    v11 = values[1:, 1:]
    v01 = values[1:, :-1]
    mask = (
        ((v00 >= level).astype(np.uint8))
        | ((v10 >= level).astype(np.uint8) << 1)
        | ((v11 >= level).astype(np.uint8) << 2)
        | ((v01 >= level).astype(np.uint8) << 3)
    )
    active = np.argwhere((mask != 0) & (mask != 15))
    if len(active) > 20_000:
        active = active[:: max(1, len(active) // 20_000)]

    def _lerp(a, b):
        d = b - a
        return 0.5 if abs(d) < 1e-12 else max(0.0, min(1.0, (level - a) / d))

    # Edge table mapping case -> pairs of edges (0=bottom, 1=right, 2=top, 3=left)
    edge_table = {
        1: ((3, 0),),
        2: ((0, 1),),
        3: ((3, 1),),
        4: ((1, 2),),
        5: ((3, 2), (0, 1)),
        6: ((0, 2),),
        7: ((3, 2),),
        8: ((2, 3),),
        9: ((0, 2),),
        10: ((0, 3), (1, 2)),
        11: ((1, 2),),
        12: ((1, 3),),
        13: ((0, 1),),
        14: ((3, 0),),
    }

    for r, c in active:
        code = int(mask[r, c])
        edges = edge_table.get(code)
        if not edges:
            continue
        p00, p10, p11, p01 = (
            values[r, c],
            values[r, c + 1],
            values[r + 1, c + 1],
            values[r + 1, c],
        )
        pts = (
            ((c + _lerp(p00, p10)) * inv, r * inv),
            ((c + 1) * inv, (r + _lerp(p10, p11)) * inv),
            ((c + _lerp(p01, p11)) * inv, (r + 1) * inv),
            (c * inv, (r + _lerp(p00, p01)) * inv),
        )
        for e0, e1 in edges:
            segs.append([pts[e0][0], pts[e0][1], pts[e1][0], pts[e1][1]])
    return segs


def build_voronoi_planes(
    analysis, bounds: SupercellBounds | None = None
) -> list[dict[str, Any]]:
    """
    Build exact clipped CCW Voronoi polygon facets from `ElfRadii.voronoi_planes`
    (or `Badelf.elf_radii.voronoi_planes`) using HalfspaceIntersection.
    """
    planes_out: list[dict[str, Any]] = []
    er = getattr(analysis, "elf_radii", analysis)
    vp = getattr(er, "voronoi_planes", None)
    sidx = getattr(er, "site_indices", None)
    if vp is None or sidx is None:
        return planes_out

    try:
        plane_points_frac, plane_vectors_frac = vp
    except Exception:
        return planes_out
    if plane_points_frac is None or len(plane_points_frac) == 0:
        return planes_out

    from scipy.spatial import HalfspaceIntersection

    struct = er.structure
    lattice = np.asarray(struct.lattice.matrix, dtype=np.float64)
    pp_cart = np.asarray(plane_points_frac, dtype=np.float64) @ lattice
    pv_cart = np.asarray(plane_vectors_frac, dtype=np.float64) @ lattice
    sidx_arr = np.asarray(sidx, dtype=np.int64)
    cell_scale = float(np.linalg.norm(lattice, axis=1).mean()) * 0.25

    def _facet_quad(center, normal):
        ref = (
            np.array([1.0, 0.0, 0.0])
            if abs(normal[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        u = np.cross(normal, ref)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        v /= np.linalg.norm(v)
        return [
            (center + (-u - v) * cell_scale).tolist(),
            (center + (u - v) * cell_scale).tolist(),
            (center + (u + v) * cell_scale).tolist(),
            (center + (-u + v) * cell_scale).tolist(),
        ]

    seen_centroids: list[np.ndarray] = []

    for s in range(len(struct)):
        mask = sidx_arr == s
        if int(np.sum(mask)) == 0:
            continue
        site = struct[s]
        sym = site.specie.symbol
        col = _rgb_hex(ATOM_COLORS.get(sym, (0.22, 0.74, 0.97)))
        pt = np.asarray(site.coords, dtype=np.float64)
        pts = pp_cart[mask]
        vecs = pv_cart[mask]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        valid_n = norms.ravel() > 1e-12
        if not np.any(valid_n):
            continue
        pts = pts[valid_n]
        vecs = vecs[valid_n]
        norms = norms[valid_n]
        n = vecs / norms
        # Orient outward from site: n · (pt - p) < 0  =>  n · x + b <= 0 at x = pt
        dots = np.einsum("ij,ij->i", n, pt[None, :] - pts)
        n = np.where(dots[:, None] > 0.0, -n, n)
        b = -np.einsum("ij,ij->i", n, pts)
        hs_eqs = np.column_stack((n, b))

        built_site_facet = False
        if len(hs_eqs) >= 4:
            try:
                hs = HalfspaceIntersection(hs_eqs, pt)
                verts = hs.intersections
                for k in range(len(hs_eqs)):
                    nk = hs_eqs[k, :3]
                    on_plane = np.abs(verts @ nk + hs_eqs[k, 3]) < 1e-4
                    if int(np.sum(on_plane)) < 3:
                        continue
                    raw_f = verts[on_plane]
                    # Deduplicate nearly identical vertices
                    uniq: list[np.ndarray] = []
                    for vpt in raw_f:
                        if not any(float(np.linalg.norm(vpt - q)) < 1e-5 for q in uniq):
                            uniq.append(vpt)
                    if len(uniq) < 3:
                        continue
                    fpts = np.asarray(uniq, dtype=np.float64)
                    center = fpts.mean(axis=0)
                    # Deduplicate shared facet between adjacent sites
                    if any(
                        float(np.linalg.norm(center - sc)) < 1e-3
                        for sc in seen_centroids
                    ):
                        built_site_facet = True
                        continue
                    ref = (
                        np.array([1.0, 0.0, 0.0])
                        if abs(nk[0]) < 0.9
                        else np.array([0.0, 1.0, 0.0])
                    )
                    u = np.cross(nk, ref)
                    u /= np.linalg.norm(u)
                    v = np.cross(nk, u)
                    v /= np.linalg.norm(v)
                    rel = fpts - center[None, :]
                    angles = np.arctan2(rel @ v, rel @ u)
                    fpts_sorted = fpts[np.argsort(angles)]
                    seen_centroids.append(center)
                    planes_out.append(
                        {
                            "index": len(planes_out),
                            "site_index": int(s),
                            "species": sym,
                            "color": col,
                            "center": center.tolist(),
                            "normal": nk.tolist(),
                            "corners": fpts_sorted.tolist(),
                        }
                    )
                    built_site_facet = True
            except Exception:
                built_site_facet = False

        if not built_site_facet:
            for k in range(len(hs_eqs)):
                center = pts[k]
                nk = hs_eqs[k, :3]
                planes_out.append(
                    {
                        "index": len(planes_out),
                        "site_index": int(s),
                        "species": sym,
                        "color": col,
                        "center": center.tolist(),
                        "normal": nk.tolist(),
                        "corners": _facet_quad(center, nk),
                    }
                )
    if bounds is not None and bounds.repeat_overlays and _is_bounds_expanded(bounds):
        shifts = _iter_cell_shifts(bounds)
        if shifts != [(0, 0, 0)]:
            base_planes = list(planes_out)
            planes_out = []
            for sa, sb, sc in shifts:
                off = (np.array([sa, sb, sc], dtype=np.float64) @ lattice).tolist()
                for p in base_planes:
                    planes_out.append(
                        {
                            **p,
                            "index": len(planes_out),
                            "center": [
                                p["center"][0] + off[0],
                                p["center"][1] + off[1],
                                p["center"][2] + off[2],
                            ],
                            "corners": [
                                [c[0] + off[0], c[1] + off[1], c[2] + off[2]]
                                for c in p["corners"]
                            ],
                        }
                    )
    return planes_out


def build_manifold_surface(
    analysis,
    manifold: str = "zero_flux",
    smooth_iterations: int = 8,
    bounds: SupercellBounds | None = None,
) -> MeshBuffer:
    """
    Build a smooth single-sheet 2D Morse manifold mesh:
      - "zero_flux": 2-saddle stable 2-manifold (maxima basin boundary walls)
      - "minima_walls": 1-saddle unstable 2-manifold (minima basin boundary walls)
    """
    bader_obj = getattr(analysis, "bader", analysis)
    kind = str(manifold).lower()
    if kind == "minima_walls":
        labels = getattr(bader_obj, "minima_basin_labels", None)
        images = getattr(bader_obj, "minima_basin_images", None)
        ext_frac = getattr(bader_obj, "minima_frac", None)
    else:
        labels = getattr(bader_obj, "maxima_basin_labels", None)
        images = getattr(bader_obj, "maxima_basin_images", None)
        ext_frac = getattr(bader_obj, "maxima_frac", None)

    if labels is None or images is None or ext_frac is None:
        return MeshBuffer.empty()
    lattice = np.asarray(bader_obj.reference_grid.matrix, dtype=np.float64)
    verts, normals, indices = extract_basin_boundary_surface(
        labels=labels,
        images=images,
        lattice=lattice,
        vacuum_label=len(ext_frac),
        smooth=smooth_iterations > 0,
        smooth_iterations=smooth_iterations,
    )
    if len(verts) == 0:
        return MeshBuffer.empty()
    if bounds is not None and bounds.repeat_overlays and _is_bounds_expanded(bounds):
        shifts = _iter_cell_shifts(bounds)
        if shifts != [(0, 0, 0)]:
            all_v = []
            all_n = []
            all_i = []
            nv = len(verts)
            for k_s, (sa, sb, sc) in enumerate(shifts):
                off = (np.array([sa, sb, sc], dtype=np.float64) @ lattice).astype(
                    np.float32
                )
                all_v.append(verts + off[None, :])
                all_n.append(normals)
                all_i.append(indices + np.uint32(k_s * nv))
            verts = np.concatenate(all_v, axis=0)
            normals = np.concatenate(all_n, axis=0)
            indices = np.concatenate(all_i, axis=0)
    return MeshBuffer(vertices=verts, normals=normals, indices=indices)


def _split_and_wrap_line_frac(p0, p1, eps=1e-12):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    v = p1 - p0
    ts = [0.0, 1.0]
    for i in range(3):
        if abs(v[i]) < eps:
            continue
        for m in range(
            int(np.floor(min(p0[i], p1[i]))),
            int(np.ceil(max(p0[i], p1[i]))),
        ):
            t = (m - p0[i]) / v[i]
            if eps < t < 1.0 - eps:
                ts.append(t)
    ts = np.unique(ts)
    ts.sort()
    segs = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        a = p0 + t0 * v
        b = p0 + t1 * v
        mid = 0.5 * (a + b)
        shift = -np.floor(mid)
        segs.append((a + shift, b + shift))
    return segs


def build_critical_points(
    analysis, bounds: SupercellBounds | None = None
) -> dict[str, Any]:
    """Extract critical-point markers and periodic Morse-graph connector segments."""
    points = []
    lattice = np.asarray(analysis.structure.lattice.matrix, dtype=np.float64)
    specs = [
        ("maxima", "maxima_frac", 3),
        ("saddle2", "saddle2_frac", 2),
        ("saddle1", "saddle1_frac", 1),
        ("minima", "minima_frac", 0),
    ]
    for kind, attr, color_id in specs:
        fracs = getattr(analysis, attr, None)
        if fracs is None:
            continue
        fracs = np.asarray(fracs, dtype=np.float64)
        if fracs.size == 0:
            continue
        color = _rgb_hex(CRIT_COLORS.get(color_id, "#FFFFFF"))
        for idx, f in enumerate(fracs):
            cart = (f % 1.0) @ lattice
            points.append(
                {
                    "kind": kind,
                    "index": idx,
                    "frac": [float(f[0]), float(f[1]), float(f[2])],
                    "position": [float(cart[0]), float(cart[1]), float(cart[2])],
                    "color": color,
                }
            )

    connections: dict[str, list[list[list[float]]]] = {
        "saddle2_maxima": [],
        "saddle1_minima": [],
        "saddle1_saddle2": [],
    }
    mg = getattr(analysis, "morse_graph", None)
    if mg is not None and hasattr(mg, "edges"):
        pair_map = {
            (2, 3): "saddle2_maxima",
            (3, 2): "saddle2_maxima",
            (1, 0): "saddle1_minima",
            (0, 1): "saddle1_minima",
            (1, 2): "saddle1_saddle2",
            (2, 1): "saddle1_saddle2",
        }
        for (i, j, _), data_dict in mg.edges.items():
            t0 = mg.nodes[i].get("type_idx")
            t1 = mg.nodes[j].get("type_idx")
            cname = pair_map.get((t0, t1))
            if not cname:
                continue
            path_arr = data_dict.get("path")
            if path_arr is not None and len(path_arr) >= 2:
                pts_f = np.asarray(path_arr, dtype=np.float64)
                for idx_p in range(len(pts_f) - 1):
                    for fa, fb in _split_and_wrap_line_frac(
                        pts_f[idx_p], pts_f[idx_p + 1]
                    ):
                        ca = (fa @ lattice).tolist()
                        cb = (fb @ lattice).tolist()
                        connections[cname].append([ca, cb])
            else:
                p0 = data_dict.get("p0")
                p1 = data_dict.get("p1")
                if p0 is None or p1 is None:
                    continue
                for fa, fb in _split_and_wrap_line_frac(p0, p1):
                    ca = (fa @ lattice).tolist()
                    cb = (fb @ lattice).tolist()
                    connections[cname].append([ca, cb])

    bader_obj = getattr(analysis, "bader", analysis)
    has_zero_flux = bool(
        getattr(bader_obj, "maxima_basin_labels", None) is not None
        and getattr(bader_obj, "maxima_basin_images", None) is not None
    )
    has_min_walls = bool(
        hasattr(bader_obj, "_minima_basin_labels")
        and getattr(bader_obj, "minima_basin_labels", None) is not None
        if analysis.__class__.__name__ == "CriticalPoints"
        else getattr(bader_obj, "_minima_basin_labels", None) is not None
    )
    has_morse = bool(
        mg is not None and hasattr(mg, "edges") and any(connections.values())
    )
    if bounds is not None and bounds.repeat_overlays and _is_bounds_expanded(bounds):
        shifts = _iter_cell_shifts(bounds)
        if shifts != [(0, 0, 0)]:
            rep_pts = []
            for sa, sb, sc in shifts:
                sh_f = np.array([sa, sb, sc], dtype=np.float64)
                sh_c = (sh_f @ lattice).tolist()
                for pt in points:
                    fc = np.mod(pt["frac"], 1.0) + sh_f
                    if not _in_frac_bounds(fc, bounds):
                        continue
                    rep_pts.append(
                        {
                            **pt,
                            "frac": [float(fc[0]), float(fc[1]), float(fc[2])],
                            "position": [
                                pt["position"][0] + sh_c[0],
                                pt["position"][1] + sh_c[1],
                                pt["position"][2] + sh_c[2],
                            ],
                        }
                    )
            points = rep_pts
            for cname in list(connections.keys()):
                base_segs = connections[cname]
                if not base_segs:
                    continue
                rep_segs = []
                for sa, sb, sc in shifts:
                    sh_c = (np.array([sa, sb, sc], dtype=np.float64) @ lattice).tolist()
                    for seg in base_segs:
                        rep_segs.append(
                            [
                                [
                                    seg[0][0] + sh_c[0],
                                    seg[0][1] + sh_c[1],
                                    seg[0][2] + sh_c[2],
                                ],
                                [
                                    seg[1][0] + sh_c[0],
                                    seg[1][1] + sh_c[1],
                                    seg[1][2] + sh_c[2],
                                ],
                            ]
                        )
                connections[cname] = rep_segs

    return {
        "points": points,
        "connections": connections,
        "has_morse_graph": has_morse,
        "available_manifolds": {
            "zero_flux": has_zero_flux,
            "minima_walls": has_min_walls,
            "bond_paths": bool(connections["saddle2_maxima"]),
            "ring_cage_paths": bool(connections["saddle1_minima"]),
            "saddle_saddle_paths": bool(connections["saddle1_saddle2"]),
        },
    }
