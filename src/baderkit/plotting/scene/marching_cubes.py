# -*- coding: utf-8 -*-
"""Zero-VTK pure-Numba Marching Tetrahedra isosurface extractor and Taubin smoother."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from baderkit.global_numba.transforms import IMAGE_TO_INT, INT_TO_IMAGE

# 6 tetrahedra decomposing the unit cube [0..1]^3 sharing diagonal (0, 6)
# Corner indices:
#   0:(0,0,0)  1:(1,0,0)  2:(1,1,0)  3:(0,1,0)
#   4:(0,0,1)  5:(1,0,1)  6:(1,1,1)  7:(0,1,1)
_TETS = np.array(
    [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ],
    dtype=np.int32,
)

_CORNER_OFFSETS = np.array(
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
    dtype=np.int32,
)


@njit(cache=True)
def _interp_edge(p0x, p0y, p0z, p1x, p1y, p1z, v0, v1, iso):
    denom = v1 - v0
    if abs(denom) < 1e-12:
        t = 0.5
    else:
        t = (iso - v0) / denom
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    return p0x + t * (p1x - p0x), p0y + t * (p1y - p0y), p0z + t * (p1z - p0z)


@njit(cache=True)
def _emit_oriented_tri(
    out_verts,
    base,
    x0,
    y0,
    z0,
    x1,
    y1,
    z1,
    x2,
    y2,
    z2,
    ox,
    oy,
    oz,
):
    """Emit triangle with winding guaranteed to face along outward vector (ox, oy, oz)."""
    e1x, e1y, e1z = x1 - x0, y1 - y0, z1 - z0
    e2x, e2y, e2z = x2 - x0, y2 - y0, z2 - z0
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    out_verts[base, 0] = x0
    out_verts[base, 1] = y0
    out_verts[base, 2] = z0
    if nx * ox + ny * oy + nz * oz < 0.0:
        out_verts[base + 1, 0] = x2
        out_verts[base + 1, 1] = y2
        out_verts[base + 1, 2] = z2
        out_verts[base + 2, 0] = x1
        out_verts[base + 2, 1] = y1
        out_verts[base + 2, 2] = z1
    else:
        out_verts[base + 1, 0] = x1
        out_verts[base + 1, 1] = y1
        out_verts[base + 1, 2] = z1
        out_verts[base + 2, 0] = x2
        out_verts[base + 2, 1] = y2
        out_verts[base + 2, 2] = z2


@njit(cache=True)
def _extract_tetra_triangles(
    field,
    iso,
    origin_i,
    origin_j,
    origin_k,
    inv_nx,
    inv_ny,
    inv_nz,
    lattice,
    tets,
    corner_offsets,
    count_only,
    clamp_unit_cell,
    out_verts,
):
    """
    Two-pass Marching Tetrahedra over a 3D subgrid (field shape nx, ny, nz).
    Outputs vertices in fractional coordinates mapped through `lattice`.
    When `count_only` is True, only counts triangles (zero dynamic allocation).
    """
    nx, ny, nz = field.shape
    cx = np.empty(8, dtype=np.float64)
    cy = np.empty(8, dtype=np.float64)
    cz = np.empty(8, dtype=np.float64)
    cv = np.empty(8, dtype=np.float64)
    inside = np.empty(4, dtype=np.int32)
    outside = np.empty(4, dtype=np.int32)
    tri_count = 0

    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                # Quick rejection test on the 8 cube corners
                all_in = True
                all_out = True
                for c in range(8):
                    val = field[
                        i + corner_offsets[c, 0],
                        j + corner_offsets[c, 1],
                        k + corner_offsets[c, 2],
                    ]
                    cv[c] = val
                    if val >= iso:
                        all_out = False
                    else:
                        all_in = False
                if all_in or all_out:
                    continue

                if not count_only:
                    for c in range(8):
                        fx = (origin_i + i + corner_offsets[c, 0]) * inv_nx
                        fy = (origin_j + j + corner_offsets[c, 1]) * inv_ny
                        fz = (origin_k + k + corner_offsets[c, 2]) * inv_nz
                        if clamp_unit_cell:
                            if fx < 0.0:
                                fx = 0.0
                            elif fx > 1.0:
                                fx = 1.0
                            if fy < 0.0:
                                fy = 0.0
                            elif fy > 1.0:
                                fy = 1.0
                            if fz < 0.0:
                                fz = 0.0
                            elif fz > 1.0:
                                fz = 1.0
                        cx[c] = (
                            fx * lattice[0, 0] + fy * lattice[1, 0] + fz * lattice[2, 0]
                        )
                        cy[c] = (
                            fx * lattice[0, 1] + fy * lattice[1, 1] + fz * lattice[2, 1]
                        )
                        cz[c] = (
                            fx * lattice[0, 2] + fy * lattice[1, 2] + fz * lattice[2, 2]
                        )

                for t_idx in range(6):
                    n_in = 0
                    n_out = 0
                    for v_idx in range(4):
                        cid = tets[t_idx, v_idx]
                        if cv[cid] >= iso:
                            inside[n_in] = cid
                            n_in += 1
                        else:
                            outside[n_out] = cid
                            n_out += 1

                    if n_in == 0 or n_in == 4:
                        continue

                    if n_in == 1 or n_in == 3:
                        if count_only:
                            tri_count += 1
                            continue
                        if n_in == 1:
                            a = inside[0]
                            b0, b1, b2 = outside[0], outside[1], outside[2]
                            # Outward: from inside corner `a` toward mean of outside corners
                            ox = (cx[b0] + cx[b1] + cx[b2]) / 3.0 - cx[a]
                            oy = (cy[b0] + cy[b1] + cy[b2]) / 3.0 - cy[a]
                            oz = (cz[b0] + cz[b1] + cz[b2]) / 3.0 - cz[a]
                        else:
                            a = outside[0]
                            b0, b1, b2 = inside[0], inside[1], inside[2]
                            # Outward: from mean of inside corners toward outside corner `a`
                            ox = cx[a] - (cx[b0] + cx[b1] + cx[b2]) / 3.0
                            oy = cy[a] - (cy[b0] + cy[b1] + cy[b2]) / 3.0
                            oz = cz[a] - (cz[b0] + cz[b1] + cz[b2]) / 3.0
                        x0, y0, z0 = _interp_edge(
                            cx[a],
                            cy[a],
                            cz[a],
                            cx[b0],
                            cy[b0],
                            cz[b0],
                            cv[a],
                            cv[b0],
                            iso,
                        )
                        x1, y1, z1 = _interp_edge(
                            cx[a],
                            cy[a],
                            cz[a],
                            cx[b1],
                            cy[b1],
                            cz[b1],
                            cv[a],
                            cv[b1],
                            iso,
                        )
                        x2, y2, z2 = _interp_edge(
                            cx[a],
                            cy[a],
                            cz[a],
                            cx[b2],
                            cy[b2],
                            cz[b2],
                            cv[a],
                            cv[b2],
                            iso,
                        )
                        _emit_oriented_tri(
                            out_verts,
                            tri_count * 3,
                            x0,
                            y0,
                            z0,
                            x1,
                            y1,
                            z1,
                            x2,
                            y2,
                            z2,
                            ox,
                            oy,
                            oz,
                        )
                        tri_count += 1
                    else:
                        # n_in == 2, n_out == 2 -> quad split into 2 consistently oriented triangles
                        if count_only:
                            tri_count += 2
                            continue
                        a0, a1 = inside[0], inside[1]
                        b0, b1 = outside[0], outside[1]
                        # Outward: from inside edge midpoint toward outside edge midpoint
                        ox = 0.5 * (cx[b0] + cx[b1]) - 0.5 * (cx[a0] + cx[a1])
                        oy = 0.5 * (cy[b0] + cy[b1]) - 0.5 * (cy[a0] + cy[a1])
                        oz = 0.5 * (cz[b0] + cz[b1]) - 0.5 * (cz[a0] + cz[a1])
                        p00x, p00y, p00z = _interp_edge(
                            cx[a0],
                            cy[a0],
                            cz[a0],
                            cx[b0],
                            cy[b0],
                            cz[b0],
                            cv[a0],
                            cv[b0],
                            iso,
                        )
                        p01x, p01y, p01z = _interp_edge(
                            cx[a0],
                            cy[a0],
                            cz[a0],
                            cx[b1],
                            cy[b1],
                            cz[b1],
                            cv[a0],
                            cv[b1],
                            iso,
                        )
                        p10x, p10y, p10z = _interp_edge(
                            cx[a1],
                            cy[a1],
                            cz[a1],
                            cx[b0],
                            cy[b0],
                            cz[b0],
                            cv[a1],
                            cv[b0],
                            iso,
                        )
                        p11x, p11y, p11z = _interp_edge(
                            cx[a1],
                            cy[a1],
                            cz[a1],
                            cx[b1],
                            cy[b1],
                            cz[b1],
                            cv[a1],
                            cv[b1],
                            iso,
                        )
                        base = tri_count * 3
                        _emit_oriented_tri(
                            out_verts,
                            base,
                            p00x,
                            p00y,
                            p00z,
                            p01x,
                            p01y,
                            p01z,
                            p11x,
                            p11y,
                            p11z,
                            ox,
                            oy,
                            oz,
                        )
                        _emit_oriented_tri(
                            out_verts,
                            base + 3,
                            p00x,
                            p00y,
                            p00z,
                            p11x,
                            p11y,
                            p11z,
                            p10x,
                            p10y,
                            p10z,
                            ox,
                            oy,
                            oz,
                        )
                        tri_count += 2

    return tri_count


def _weld_vertices(
    verts: NDArray[np.float64], quantize: float = 1e-5
) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Merge coincident triangle vertices so normals and Taubin smoothing are seamless."""
    if len(verts) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=np.uint32),
        )
    keys = np.round(verts / quantize).astype(np.int64)
    # Use structured view for fast vectorized unique
    view = (
        np.ascontiguousarray(keys)
        .view(np.dtype((np.void, keys.dtype.itemsize * 3)))
        .ravel()
    )
    _, first_idx, inverse = np.unique(view, return_index=True, return_inverse=True)
    unique_verts = verts[first_idx].astype(np.float32, copy=False)
    indices = inverse.astype(np.uint32, copy=False)
    return unique_verts, indices


@njit(cache=True)
def _compute_normals_numba(vertices, indices):
    n_verts = vertices.shape[0]
    normals = np.zeros((n_verts, 3), dtype=np.float64)
    n_tris = indices.shape[0] // 3
    for t in range(n_tris):
        i0 = indices[3 * t]
        i1 = indices[3 * t + 1]
        i2 = indices[3 * t + 2]
        ax = vertices[i1, 0] - vertices[i0, 0]
        ay = vertices[i1, 1] - vertices[i0, 1]
        az = vertices[i1, 2] - vertices[i0, 2]
        bx = vertices[i2, 0] - vertices[i0, 0]
        by = vertices[i2, 1] - vertices[i0, 1]
        bz = vertices[i2, 2] - vertices[i0, 2]
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        normals[i0, 0] += nx
        normals[i0, 1] += ny
        normals[i0, 2] += nz
        normals[i1, 0] += nx
        normals[i1, 1] += ny
        normals[i1, 2] += nz
        normals[i2, 0] += nx
        normals[i2, 1] += ny
        normals[i2, 2] += nz

    out = np.empty((n_verts, 3), dtype=np.float32)
    for i in range(n_verts):
        lx = normals[i, 0]
        ly = normals[i, 1]
        lz = normals[i, 2]
        norm = (lx * lx + ly * ly + lz * lz) ** 0.5
        if norm > 1e-12:
            inv = 1.0 / norm
            out[i, 0] = lx * inv
            out[i, 1] = ly * inv
            out[i, 2] = lz * inv
        else:
            out[i, 0] = 0.0
            out[i, 1] = 0.0
            out[i, 2] = 1.0
    return out


def compute_vertex_normals(
    vertices: NDArray[np.float32], indices: NDArray[np.uint32]
) -> NDArray[np.float32]:
    """Compute area-weighted smooth vertex normals."""
    if len(vertices) == 0 or len(indices) == 0:
        return np.empty((0, 3), dtype=np.float32)
    return _compute_normals_numba(
        np.ascontiguousarray(vertices, dtype=np.float32),
        np.ascontiguousarray(indices, dtype=np.uint32),
    )


@njit(cache=True)
def _taubin_step(verts, indices, factor, pinned):
    n_verts = verts.shape[0]
    acc = np.zeros((n_verts, 3), dtype=np.float64)
    counts = np.zeros(n_verts, dtype=np.int32)
    n_tris = indices.shape[0] // 3
    for t in range(n_tris):
        i0 = indices[3 * t]
        i1 = indices[3 * t + 1]
        i2 = indices[3 * t + 2]
        # Accumulate edge neighbor positions
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            acc[a, 0] += verts[b, 0]
            acc[a, 1] += verts[b, 1]
            acc[a, 2] += verts[b, 2]
            counts[a] += 1
            acc[b, 0] += verts[a, 0]
            acc[b, 1] += verts[a, 1]
            acc[b, 2] += verts[a, 2]
            counts[b] += 1
    out = np.empty_like(verts)
    for i in range(n_verts):
        c = counts[i]
        if c > 0 and not pinned[i]:
            inv = 1.0 / c
            dx = acc[i, 0] * inv - verts[i, 0]
            dy = acc[i, 1] * inv - verts[i, 1]
            dz = acc[i, 2] * inv - verts[i, 2]
            out[i, 0] = verts[i, 0] + factor * dx
            out[i, 1] = verts[i, 1] + factor * dy
            out[i, 2] = verts[i, 2] + factor * dz
        else:
            out[i, 0] = verts[i, 0]
            out[i, 1] = verts[i, 1]
            out[i, 2] = verts[i, 2]
    return out


def taubin_smooth(
    vertices: NDArray[np.float32],
    indices: NDArray[np.uint32],
    iterations: int = 20,
    lamb: float = 0.5,
    mu: float = -0.52,
    pinned: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Volume-preserving Taubin smoothing (alternating shrink/inflate Laplacian steps)."""
    if iterations <= 0 or len(vertices) == 0 or len(indices) == 0:
        return vertices
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    idx = np.ascontiguousarray(indices, dtype=np.uint32)
    if pinned is None:
        pin = np.zeros(len(verts), dtype=np.bool_)
    else:
        pin = np.ascontiguousarray(pinned, dtype=np.bool_)
    for _ in range(iterations):
        verts = _taubin_step(verts, idx, lamb, pin)
        verts = _taubin_step(verts, idx, mu, pin)
    return verts.astype(np.float32)


def _pin_boundary_mask(
    vertices: NDArray[np.float32],
    lattice: NDArray[np.float64],
    eps: float = 1e-4,
    box_frac_bounds: tuple[float, float, float, float, float, float] | None = None,
) -> NDArray[np.bool_]:
    """Return True for vertices lying on any of the 6 boundary box faces."""
    if len(vertices) == 0:
        return np.empty(0, dtype=np.bool_)
    try:
        inv_lat = np.linalg.inv(lattice)
    except np.linalg.LinAlgError:
        return np.zeros(len(vertices), dtype=np.bool_)
    fa0, fa1, fb0, fb1, fc0, fc1 = (
        box_frac_bounds
        if box_frac_bounds is not None
        else (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    )
    frac = vertices.astype(np.float64) @ inv_lat
    on_lo = (
        (frac[:, 0] <= fa0 + eps)
        | (frac[:, 1] <= fb0 + eps)
        | (frac[:, 2] <= fc0 + eps)
    )
    on_hi = (
        (frac[:, 0] >= fa1 - eps)
        | (frac[:, 1] >= fb1 - eps)
        | (frac[:, 2] >= fc1 - eps)
    )
    return (on_lo | on_hi).astype(np.bool_)


@njit(cache=True)
def _emit_oriented_tri_with_scalars(
    out_verts,
    out_scalars,
    base,
    x0,
    y0,
    z0,
    s0,
    x1,
    y1,
    z1,
    s1,
    x2,
    y2,
    z2,
    s2,
    ox,
    oy,
    oz,
):
    e1x, e1y, e1z = x1 - x0, y1 - y0, z1 - z0
    e2x, e2y, e2z = x2 - x0, y2 - y0, z2 - z0
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    out_verts[base, 0] = x0
    out_verts[base, 1] = y0
    out_verts[base, 2] = z0
    out_scalars[base] = s0
    if nx * ox + ny * oy + nz * oz < 0.0:
        out_verts[base + 1, 0] = x2
        out_verts[base + 1, 1] = y2
        out_verts[base + 1, 2] = z2
        out_scalars[base + 1] = s2
        out_verts[base + 2, 0] = x1
        out_verts[base + 2, 1] = y1
        out_verts[base + 2, 2] = z1
        out_scalars[base + 2] = s1
    else:
        out_verts[base + 1, 0] = x1
        out_verts[base + 1, 1] = y1
        out_verts[base + 1, 2] = z1
        out_scalars[base + 1] = s1
        out_verts[base + 2, 0] = x2
        out_verts[base + 2, 1] = y2
        out_verts[base + 2, 2] = z2
        out_scalars[base + 2] = s2


@njit(cache=True)
def _tri_2d_emit(
    out_verts,
    out_scalars,
    tri_count,
    count_only,
    x0,
    y0,
    z0,
    v0,
    x1,
    y1,
    z1,
    v1,
    x2,
    y2,
    z2,
    v2,
    iso,
    fnx,
    fny,
    fnz,
):
    """Clip a 2D face triangle against `v >= iso` and emit outward-oriented tris + scalars."""
    in0 = v0 >= iso
    in1 = v1 >= iso
    in2 = v2 >= iso
    n_in = (1 if in0 else 0) + (1 if in1 else 0) + (1 if in2 else 0)
    if n_in == 0:
        return tri_count
    if n_in == 3:
        if not count_only:
            _emit_oriented_tri_with_scalars(
                out_verts,
                out_scalars,
                tri_count * 3,
                x0,
                y0,
                z0,
                v0,
                x1,
                y1,
                z1,
                v1,
                x2,
                y2,
                z2,
                v2,
                fnx,
                fny,
                fnz,
            )
        return tri_count + 1
    if n_in == 1:
        if count_only:
            return tri_count + 1
        if in0:
            ax, ay, az, av = x0, y0, z0, v0
            bx, by, bz, bv = x1, y1, z1, v1
            cx, cy, cz, cv = x2, y2, z2, v2
        elif in1:
            ax, ay, az, av = x1, y1, z1, v1
            bx, by, bz, bv = x2, y2, z2, v2
            cx, cy, cz, cv = x0, y0, z0, v0
        else:
            ax, ay, az, av = x2, y2, z2, v2
            bx, by, bz, bv = x0, y0, z0, v0
            cx, cy, cz, cv = x1, y1, z1, v1
        q1x, q1y, q1z = _interp_edge(ax, ay, az, bx, by, bz, av, bv, iso)
        q2x, q2y, q2z = _interp_edge(ax, ay, az, cx, cy, cz, av, cv, iso)
        _emit_oriented_tri_with_scalars(
            out_verts,
            out_scalars,
            tri_count * 3,
            ax,
            ay,
            az,
            av,
            q1x,
            q1y,
            q1z,
            iso,
            q2x,
            q2y,
            q2z,
            iso,
            fnx,
            fny,
            fnz,
        )
        return tri_count + 1
    # n_in == 2
    if count_only:
        return tri_count + 2
    if not in0:
        cx, cy, cz, cv = x0, y0, z0, v0
        ax, ay, az, av = x1, y1, z1, v1
        bx, by, bz, bv = x2, y2, z2, v2
    elif not in1:
        cx, cy, cz, cv = x1, y1, z1, v1
        ax, ay, az, av = x2, y2, z2, v2
        bx, by, bz, bv = x0, y0, z0, v0
    else:
        cx, cy, cz, cv = x2, y2, z2, v2
        ax, ay, az, av = x0, y0, z0, v0
        bx, by, bz, bv = x1, y1, z1, v1
    q1x, q1y, q1z = _interp_edge(ax, ay, az, cx, cy, cz, av, cv, iso)
    q2x, q2y, q2z = _interp_edge(bx, by, bz, cx, cy, cz, bv, cv, iso)
    base = tri_count * 3
    _emit_oriented_tri_with_scalars(
        out_verts,
        out_scalars,
        base,
        ax,
        ay,
        az,
        av,
        bx,
        by,
        bz,
        bv,
        q2x,
        q2y,
        q2z,
        iso,
        fnx,
        fny,
        fnz,
    )
    _emit_oriented_tri_with_scalars(
        out_verts,
        out_scalars,
        base + 3,
        ax,
        ay,
        az,
        av,
        q2x,
        q2y,
        q2z,
        iso,
        q1x,
        q1y,
        q1z,
        iso,
        fnx,
        fny,
        fnz,
    )
    return tri_count + 2


@njit(cache=True)
def _extract_single_face_cap(
    slice2d,
    iso,
    axis,
    fixed_frac,
    o_u,
    o_v,
    inv_nu,
    inv_nv,
    lattice,
    fnx,
    fny,
    fnz,
    count_only,
    out_verts,
    out_scalars,
    tri_count,
):
    nu, nv = slice2d.shape
    for u in range(nu - 1):
        fu0 = (o_u + u) * inv_nu
        fu1 = (o_u + u + 1) * inv_nu
        for v in range(nv - 1):
            v00 = slice2d[u, v]
            v10 = slice2d[u + 1, v]
            v11 = slice2d[u + 1, v + 1]
            v01 = slice2d[u, v + 1]
            if v00 < iso and v10 < iso and v11 < iso and v01 < iso:
                continue
            fv0 = (o_v + v) * inv_nv
            fv1 = (o_v + v + 1) * inv_nv
            if axis == 0:
                # u -> y, v -> z, fixed -> x
                fa00, fb00, fc00 = fixed_frac, fu0, fv0
                fa10, fb10, fc10 = fixed_frac, fu1, fv0
                fa11, fb11, fc11 = fixed_frac, fu1, fv1
                fa01, fb01, fc01 = fixed_frac, fu0, fv1
            elif axis == 1:
                # u -> x, v -> z, fixed -> y
                fa00, fb00, fc00 = fu0, fixed_frac, fv0
                fa10, fb10, fc10 = fu1, fixed_frac, fv0
                fa11, fb11, fc11 = fu1, fixed_frac, fv1
                fa01, fb01, fc01 = fu0, fixed_frac, fv1
            else:
                # u -> x, v -> y, fixed -> z
                fa00, fb00, fc00 = fu0, fv0, fixed_frac
                fa10, fb10, fc10 = fu1, fv0, fixed_frac
                fa11, fb11, fc11 = fu1, fv1, fixed_frac
                fa01, fb01, fc01 = fu0, fv1, fixed_frac

            x00 = fa00 * lattice[0, 0] + fb00 * lattice[1, 0] + fc00 * lattice[2, 0]
            y00 = fa00 * lattice[0, 1] + fb00 * lattice[1, 1] + fc00 * lattice[2, 1]
            z00 = fa00 * lattice[0, 2] + fb00 * lattice[1, 2] + fc00 * lattice[2, 2]

            x10 = fa10 * lattice[0, 0] + fb10 * lattice[1, 0] + fc10 * lattice[2, 0]
            y10 = fa10 * lattice[0, 1] + fb10 * lattice[1, 1] + fc10 * lattice[2, 1]
            z10 = fa10 * lattice[0, 2] + fb10 * lattice[1, 2] + fc10 * lattice[2, 2]

            x11 = fa11 * lattice[0, 0] + fb11 * lattice[1, 0] + fc11 * lattice[2, 0]
            y11 = fa11 * lattice[0, 1] + fb11 * lattice[1, 1] + fc11 * lattice[2, 1]
            z11 = fa11 * lattice[0, 2] + fb11 * lattice[1, 2] + fc11 * lattice[2, 2]

            x01 = fa01 * lattice[0, 0] + fb01 * lattice[1, 0] + fc01 * lattice[2, 0]
            y01 = fa01 * lattice[0, 1] + fb01 * lattice[1, 1] + fc01 * lattice[2, 1]
            z01 = fa01 * lattice[0, 2] + fb01 * lattice[1, 2] + fc01 * lattice[2, 2]

            # Split along diagonal (0,0)-(1,1) to match _TETS cube diagonal (0,6)
            tri_count = _tri_2d_emit(
                out_verts,
                out_scalars,
                tri_count,
                count_only,
                x00,
                y00,
                z00,
                v00,
                x10,
                y10,
                z10,
                v10,
                x11,
                y11,
                z11,
                v11,
                iso,
                fnx,
                fny,
                fnz,
            )
            tri_count = _tri_2d_emit(
                out_verts,
                out_scalars,
                tri_count,
                count_only,
                x00,
                y00,
                z00,
                v00,
                x11,
                y11,
                z11,
                v11,
                x01,
                y01,
                z01,
                v01,
                iso,
                fnx,
                fny,
                fnz,
            )
    return tri_count


def _unit_face_normal(
    v1: NDArray[np.float64],
    v2: NDArray[np.float64],
    third: NDArray[np.float64],
    positive_side: bool,
) -> tuple[float, float, float]:
    n = np.cross(v1, v2)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        return (0.0, 0.0, 1.0)
    n = n / norm
    dot = float(np.dot(n, third))
    if (positive_side and dot < 0.0) or (not positive_side and dot > 0.0):
        n = -n
    return (float(n[0]), float(n[1]), float(n[2]))


def _extract_face_caps(
    field: NDArray[np.float64],
    iso: float,
    oi: int,
    oj: int,
    ok: int,
    orig_nx: int,
    orig_ny: int,
    orig_nz: int,
    lattice: NDArray[np.float64],
    box_frac_bounds: tuple[float, float, float, float, float, float] | None = None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.uint32],
    NDArray[np.float32],
]:
    """Generate crisp flat cap triangles + per-vertex scalars on outer box faces."""
    nx, ny, nz = field.shape
    inv_nx, inv_ny, inv_nz = 1.0 / orig_nx, 1.0 / orig_ny, 1.0 / orig_nz
    a, b, c = lattice[0], lattice[1], lattice[2]

    fa0, fa1, fb0, fb1, fc0, fc1 = (
        box_frac_bounds
        if box_frac_bounds is not None
        else (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    )
    i_lo = int(round(fa0 * orig_nx))
    i_hi = int(round(fa1 * orig_nx))
    j_lo = int(round(fb0 * orig_ny))
    j_hi = int(round(fb1 * orig_ny))
    k_lo = int(round(fc0 * orig_nz))
    k_hi = int(round(fc1 * orig_nz))

    faces = []
    if oi == i_lo:
        fn = _unit_face_normal(b, c, a, False)
        faces.append((field[0, :, :], 0, float(fa0), oj, ok, inv_ny, inv_nz, fn))
    if oi + nx - 1 == i_hi:
        fn = _unit_face_normal(b, c, a, True)
        faces.append((field[nx - 1, :, :], 0, float(fa1), oj, ok, inv_ny, inv_nz, fn))
    if oj == j_lo:
        fn = _unit_face_normal(a, c, b, False)
        faces.append((field[:, 0, :], 1, float(fb0), oi, ok, inv_nx, inv_nz, fn))
    if oj + ny - 1 == j_hi:
        fn = _unit_face_normal(a, c, b, True)
        faces.append((field[:, ny - 1, :], 1, float(fb1), oi, ok, inv_nx, inv_nz, fn))
    if ok == k_lo:
        fn = _unit_face_normal(a, b, c, False)
        faces.append((field[:, :, 0], 2, float(fc0), oi, oj, inv_nx, inv_ny, fn))
    if ok + nz - 1 == k_hi:
        fn = _unit_face_normal(a, b, c, True)
        faces.append((field[:, :, nz - 1], 2, float(fc1), oi, oj, inv_nx, inv_ny, fn))

    if not faces:
        empty_v = np.empty((0, 3), dtype=np.float32)
        return (
            empty_v,
            empty_v.copy(),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float32),
        )

    dummy = np.empty((1, 3), dtype=np.float64)
    dummy_s = np.empty(1, dtype=np.float64)
    total_tris = 0
    for sl, axis, ffrac, ou, ov, inv_u, inv_v, fn in faces:
        total_tris = _extract_single_face_cap(
            np.ascontiguousarray(sl, dtype=np.float64),
            iso,
            axis,
            ffrac,
            ou,
            ov,
            inv_u,
            inv_v,
            lattice,
            fn[0],
            fn[1],
            fn[2],
            True,
            dummy,
            dummy_s,
            total_tris,
        )
    if total_tris == 0:
        empty_v = np.empty((0, 3), dtype=np.float32)
        return (
            empty_v,
            empty_v.copy(),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float32),
        )

    cap_verts = np.empty((total_tris * 3, 3), dtype=np.float64)
    cap_scalars = np.empty(total_tris * 3, dtype=np.float64)
    cap_normals = np.empty((total_tris * 3, 3), dtype=np.float32)
    cur = 0
    for sl, axis, ffrac, ou, ov, inv_u, inv_v, fn in faces:
        prev = cur
        cur = _extract_single_face_cap(
            np.ascontiguousarray(sl, dtype=np.float64),
            iso,
            axis,
            ffrac,
            ou,
            ov,
            inv_u,
            inv_v,
            lattice,
            fn[0],
            fn[1],
            fn[2],
            False,
            cap_verts,
            cap_scalars,
            cur,
        )
        if cur > prev:
            cap_normals[prev * 3 : cur * 3, 0] = fn[0]
            cap_normals[prev * 3 : cur * 3, 1] = fn[1]
            cap_normals[prev * 3 : cur * 3, 2] = fn[2]

    indices = np.arange(total_tris * 3, dtype=np.uint32)
    return (
        cap_verts.astype(np.float32),
        cap_normals,
        indices,
        cap_scalars.astype(np.float32),
    )


def extract_isosurface(
    field: NDArray,
    iso_value: float,
    lattice: NDArray,
    full_shape: tuple[int, int, int] | None = None,
    origin: tuple[int, int, int] = (0, 0, 0),
    periodic_pad: bool = False,
    smooth: bool = True,
    smooth_iterations: int = 20,
    cap_boundary: bool = False,
    return_cap_scalars: bool = False,
    include_surface: bool = True,
    box_frac_bounds: tuple[float, float, float, float, float, float] | None = None,
):
    """
    Extract an isosurface using pure-Numba Marching Tetrahedra.

    When `return_cap_scalars=True`, returns `(vertices, normals, indices, scalars)`
    where curved surface vertices have `NaN` (sentinel for solid surface color)
    and flat unit-cell boundary cap vertices carry their exact `float32` field value.
    When `include_surface=False`, only boundary caps are extracted (if `cap_boundary=True`).
    """
    arr = np.asarray(field, dtype=np.float64)
    if (
        (not include_surface and not cap_boundary)
        or arr.ndim != 3
        or min(arr.shape) < 2
    ):
        empty_v = np.empty((0, 3), dtype=np.float32)
        if return_cap_scalars:
            return (
                empty_v,
                empty_v.copy(),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
            )
        return empty_v, empty_v.copy(), np.empty(0, dtype=np.uint32)

    orig_nx, orig_ny, orig_nz = full_shape if full_shape is not None else arr.shape
    oi, oj, ok = origin

    if periodic_pad:
        arr = np.pad(arr, pad_width=((0, 1), (0, 1), (0, 1)), mode="wrap")

    arr = np.ascontiguousarray(arr)
    lat = np.ascontiguousarray(lattice, dtype=np.float64)
    inv_nx, inv_ny, inv_nz = 1.0 / orig_nx, 1.0 / orig_ny, 1.0 / orig_nz
    iso = float(iso_value)

    if include_surface:
        dummy = np.empty((1, 3), dtype=np.float64)
        n_tris = _extract_tetra_triangles(
            arr,
            iso,
            oi,
            oj,
            ok,
            inv_nx,
            inv_ny,
            inv_nz,
            lat,
            _TETS,
            _CORNER_OFFSETS,
            True,
            False,
            dummy,
        )
    else:
        n_tris = 0

    if n_tris > 0:
        raw_verts = np.empty((n_tris * 3, 3), dtype=np.float64)
        _extract_tetra_triangles(
            arr,
            iso,
            oi,
            oj,
            ok,
            inv_nx,
            inv_ny,
            inv_nz,
            lat,
            _TETS,
            _CORNER_OFFSETS,
            False,
            False,
            raw_verts,
        )
        verts, indices = _weld_vertices(raw_verts)
        if smooth and smooth_iterations > 0 and len(verts) > 0:
            pinned = (
                _pin_boundary_mask(verts, lat, box_frac_bounds=box_frac_bounds)
                if cap_boundary
                else None
            )
            verts = taubin_smooth(
                verts, indices, iterations=smooth_iterations, pinned=pinned
            )
        normals = compute_vertex_normals(verts, indices)
        scalars = np.full(len(verts), np.nan, dtype=np.float32)
    else:
        verts = np.empty((0, 3), dtype=np.float32)
        normals = np.empty((0, 3), dtype=np.float32)
        indices = np.empty(0, dtype=np.uint32)
        scalars = np.empty(0, dtype=np.float32)

    if cap_boundary:
        cap_v, cap_n, cap_i, cap_s = _extract_face_caps(
            arr,
            iso,
            oi,
            oj,
            ok,
            orig_nx,
            orig_ny,
            orig_nz,
            lat,
            box_frac_bounds=box_frac_bounds,
        )
        if len(cap_v) > 0:
            if len(verts) > 0:
                offset = np.uint32(len(verts))
                verts = np.vstack((verts, cap_v))
                normals = np.vstack((normals, cap_n))
                indices = np.concatenate((indices, cap_i + offset))
                scalars = np.concatenate((scalars, cap_s))
            else:
                verts, normals, indices, scalars = cap_v, cap_n, cap_i, cap_s

    if len(verts) == 0:
        empty_v = np.empty((0, 3), dtype=np.float32)
        if return_cap_scalars:
            return (
                empty_v,
                empty_v.copy(),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
            )
        return empty_v, empty_v.copy(), np.empty(0, dtype=np.uint32)
    if return_cap_scalars:
        return verts, normals, indices, scalars
    return verts, normals, indices


@njit(cache=True)
def _is_diff_basin(l0, img0, l1, img1, ssi, ssj, ssk, vac_label):
    if l1 == vac_label:
        return False
    if l0 != l1:
        return True
    if img0 >= 27 or img1 >= 27:
        return True
    if ssi == 0 and ssj == 0 and ssk == 0:
        return img0 != img1
    si1 = INT_TO_IMAGE[img1, 0] + ssi
    sj1 = INT_TO_IMAGE[img1, 1] + ssj
    sk1 = INT_TO_IMAGE[img1, 2] + ssk
    if si1 < -1 or si1 > 1 or sj1 < -1 or sj1 > 1 or sk1 < -1 or sk1 > 1:
        return True
    return IMAGE_TO_INT[si1, sj1, sk1] != img0


@njit(cache=True)
def _frac_to_cart_scalar(fx, fy, fz, lat):
    return (
        fx * lat[0, 0] + fy * lat[1, 0] + fz * lat[2, 0],
        fx * lat[0, 1] + fy * lat[1, 1] + fz * lat[2, 1],
        fx * lat[0, 2] + fy * lat[1, 2] + fz * lat[2, 2],
    )


@njit(cache=True)
def _emit_quad_faces(out_verts, base, p00, p10, p11, p01):
    out_verts[base, 0] = p00[0]
    out_verts[base, 1] = p00[1]
    out_verts[base, 2] = p00[2]
    out_verts[base + 1, 0] = p10[0]
    out_verts[base + 1, 1] = p10[1]
    out_verts[base + 1, 2] = p10[2]
    out_verts[base + 2, 0] = p11[0]
    out_verts[base + 2, 1] = p11[1]
    out_verts[base + 2, 2] = p11[2]
    out_verts[base + 3, 0] = p00[0]
    out_verts[base + 3, 1] = p00[1]
    out_verts[base + 3, 2] = p00[2]
    out_verts[base + 4, 0] = p11[0]
    out_verts[base + 4, 1] = p11[1]
    out_verts[base + 4, 2] = p11[2]
    out_verts[base + 5, 0] = p01[0]
    out_verts[base + 5, 1] = p01[1]
    out_verts[base + 5, 2] = p01[2]


@njit(cache=True)
def _extract_basin_boundary_quads(
    labels,
    images,
    lattice,
    vac_label,
    count_only,
    out_verts,
):
    nx, ny, nz = labels.shape
    inv_nx = 1.0 / float(nx)
    inv_ny = 1.0 / float(ny)
    inv_nz = 1.0 / float(nz)
    tri_count = 0

    for i in range(nx):
        ip = i + 1
        ssi = 0
        if ip >= nx:
            ip = 0
            ssi = 1
        fxi0 = max(0.0, (i - 0.5) * inv_nx)
        fxi1 = min(1.0, (i + 0.5) * inv_nx)
        fx_face = (i + 0.5) * inv_nx
        for j in range(ny):
            jp = j + 1
            ssj = 0
            if jp >= ny:
                jp = 0
                ssj = 1
            fyj0 = max(0.0, (j - 0.5) * inv_ny)
            fyj1 = min(1.0, (j + 0.5) * inv_ny)
            fy_face = (j + 0.5) * inv_ny
            for k in range(nz):
                l0 = labels[i, j, k]
                if l0 == vac_label:
                    continue
                img0 = images[i, j, k]
                kp = k + 1
                ssk = 0
                if kp >= nz:
                    kp = 0
                    ssk = 1
                fzk0 = max(0.0, (k - 0.5) * inv_nz)
                fzk1 = min(1.0, (k + 0.5) * inv_nz)
                fz_face = (k + 0.5) * inv_nz

                # +X face
                if _is_diff_basin(
                    l0, img0, labels[ip, j, k], images[ip, j, k], ssi, 0, 0, vac_label
                ):
                    if not count_only:
                        p00 = _frac_to_cart_scalar(fx_face, fyj0, fzk0, lattice)
                        p10 = _frac_to_cart_scalar(fx_face, fyj1, fzk0, lattice)
                        p11 = _frac_to_cart_scalar(fx_face, fyj1, fzk1, lattice)
                        p01 = _frac_to_cart_scalar(fx_face, fyj0, fzk1, lattice)
                        _emit_quad_faces(out_verts, tri_count * 3, p00, p10, p11, p01)
                    tri_count += 2

                # +Y face
                if _is_diff_basin(
                    l0, img0, labels[i, jp, k], images[i, jp, k], 0, ssj, 0, vac_label
                ):
                    if not count_only:
                        p00 = _frac_to_cart_scalar(fxi0, fy_face, fzk0, lattice)
                        p10 = _frac_to_cart_scalar(fxi0, fy_face, fzk1, lattice)
                        p11 = _frac_to_cart_scalar(fxi1, fy_face, fzk1, lattice)
                        p01 = _frac_to_cart_scalar(fxi1, fy_face, fzk0, lattice)
                        _emit_quad_faces(out_verts, tri_count * 3, p00, p10, p11, p01)
                    tri_count += 2

                # +Z face
                if _is_diff_basin(
                    l0, img0, labels[i, j, kp], images[i, j, kp], 0, 0, ssk, vac_label
                ):
                    if not count_only:
                        p00 = _frac_to_cart_scalar(fxi0, fyj0, fz_face, lattice)
                        p10 = _frac_to_cart_scalar(fxi1, fyj0, fz_face, lattice)
                        p11 = _frac_to_cart_scalar(fxi1, fyj1, fz_face, lattice)
                        p01 = _frac_to_cart_scalar(fxi0, fyj1, fz_face, lattice)
                        _emit_quad_faces(out_verts, tri_count * 3, p00, p10, p11, p01)
                    tri_count += 2

    return tri_count


def _extract_basin_boundary_quads_smooth_fallback(
    labels: NDArray,
    images: NDArray,
    lattice: NDArray,
    vacuum_label: int,
    smooth: bool = True,
    smooth_iterations: int = 24,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32]]:
    lbl = np.ascontiguousarray(labels)
    img = np.ascontiguousarray(images)
    lat = np.ascontiguousarray(lattice, dtype=np.float64)
    vac = int(vacuum_label)

    dummy = np.empty((1, 3), dtype=np.float64)
    n_tris = _extract_basin_boundary_quads(lbl, img, lat, vac, True, dummy)
    if n_tris == 0:
        empty_v = np.empty((0, 3), dtype=np.float32)
        return empty_v, empty_v.copy(), np.empty(0, dtype=np.uint32)

    raw_verts = np.empty((n_tris * 3, 3), dtype=np.float64)
    _extract_basin_boundary_quads(lbl, img, lat, vac, False, raw_verts)
    verts, indices = _weld_vertices(raw_verts)
    if smooth and smooth_iterations > 0 and len(verts) > 0:
        pinned = _pin_boundary_mask(verts, lat, eps=1.0 / max(1, max(lbl.shape)))
        verts = taubin_smooth(
            verts, indices, iterations=smooth_iterations, pinned=pinned
        )
    normals = compute_vertex_normals(verts, indices)
    return verts, normals, indices


def _compact_mesh_subset(
    verts: NDArray[np.float32], tris: NDArray[np.uint32]
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32]]:
    used, inv = np.unique(tris.ravel(), return_inverse=True)
    v_sub = np.ascontiguousarray(verts[used], dtype=np.float32)
    i_sub = np.ascontiguousarray(inv, dtype=np.uint32)
    n_sub = compute_vertex_normals(v_sub, i_sub)
    return v_sub, n_sub, i_sub


def extract_basin_boundary_surface(
    labels: NDArray,
    images: NDArray,
    lattice: NDArray,
    vacuum_label: int,
    smooth: bool = True,
    smooth_iterations: int = 8,
    sigma: float = 0.70,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32]]:
    """
    Extract a smooth single-sheet 2D basin boundary surface using periodically
    image-shifted Gaussian-smoothed probability fields and Marching Tetrahedra.

    Padding periodically across unit-cell faces with unwrapped periodic image
    vectors ensures surfaces meet all 6 faces seamlessly with zero edge gaps or
    nearest-neighbor warping, and trilinear centroid evaluation aligns
    triple-junction intersections tightly with 1D Morse paths.
    """
    lbl = np.ascontiguousarray(labels)
    img = np.ascontiguousarray(images)
    lat = np.ascontiguousarray(lattice, dtype=np.float64)
    vac = int(vacuum_label)

    nx, ny, nz = (int(lbl.shape[0]), int(lbl.shape[1]), int(lbl.shape[2]))
    full_shape = (nx, ny, nz)

    sig = float(sigma)
    halo = max(2, int(np.ceil(3.0 * sig)))
    pad_lo = max(3, halo)
    pad_hi = pad_lo + 1  # closed unit cell covers [pad_lo : pad_lo + n + 1]
    pnx, pny, pnz = nx + pad_lo + pad_hi, ny + pad_lo + pad_hi, nz + pad_lo + pad_hi
    cell_nx, cell_ny, cell_nz = nx + 1, ny + 1, nz + 1

    # Unwrapped periodic indices & wrap vectors:
    # verified convention: v_unwrapped(i) = INT_TO_IMAGE[img[i % n]] + (i // n)
    ix = np.arange(-pad_lo, nx + pad_hi, dtype=np.int64)
    iy = np.arange(-pad_lo, ny + pad_hi, dtype=np.int64)
    iz = np.arange(-pad_lo, nz + pad_hi, dtype=np.int64)
    wx, mx = np.divmod(ix, nx)
    wy, my = np.divmod(iy, ny)
    wz, mz = np.divmod(iz, nz)

    lbl_p = lbl[np.ix_(mx, my, mz)].astype(np.int32)
    img_p = img[np.ix_(mx, my, mz)].astype(np.int32)
    valid = (lbl_p != vac) & (img_p >= 0) & (img_p < 27)
    safe_img = np.where(valid, img_p, 0)
    lut = np.asarray(INT_TO_IMAGE, dtype=np.int32)
    v0 = lut[safe_img, 0] + wx[:, None, None].astype(np.int32)
    v1 = lut[safe_img, 1] + wy[None, :, None].astype(np.int32)
    v2 = lut[safe_img, 2] + wz[None, None, :].astype(np.int32)
    v_min = (
        min(int(v0[valid].min()), int(v1[valid].min()), int(v2[valid].min()))
        if np.any(valid)
        else 0
    )
    v_max = (
        max(int(v0[valid].max()), int(v1[valid].max()), int(v2[valid].max()))
        if np.any(valid)
        else 0
    )
    span = max(1, v_max - v_min + 1)
    pad_keys = (
        lbl_p * (span * span * span)
        + (v0 - v_min) * (span * span)
        + (v1 - v_min) * span
        + (v2 - v_min)
    )
    pad_keys[~valid] = -1

    cell_keys = pad_keys[
        pad_lo : pad_lo + cell_nx,
        pad_lo : pad_lo + cell_ny,
        pad_lo : pad_lo + cell_nz,
    ]
    uniq = np.unique(cell_keys)
    uniq = uniq[uniq >= 0]
    k_count = len(uniq)
    if k_count < 2:
        empty_v = np.empty((0, 3), dtype=np.float32)
        return empty_v, empty_v.copy(), np.empty(0, dtype=np.uint32)

    if k_count > 64:
        return _extract_basin_boundary_quads_smooth_fallback(
            lbl,
            img,
            lat,
            vac,
            smooth=smooth,
            smooth_iterations=max(16, smooth_iterations),
        )

    from scipy.ndimage import gaussian_filter, map_coordinates

    probs = np.zeros((k_count, cell_nx, cell_ny, cell_nz), dtype=np.float32)
    bboxes: list[tuple[int, int, int, int, int, int] | None] = [None] * k_count

    for idx, k_val in enumerate(uniq):
        hit = pad_keys == k_val
        if not np.any(hit):
            continue
        xs = np.flatnonzero(hit.any(axis=(1, 2)))
        ys = np.flatnonzero(hit.any(axis=(0, 2)))
        zs = np.flatnonzero(hit.any(axis=(0, 1)))
        px0, px1 = max(0, int(xs[0]) - halo), min(pnx, int(xs[-1]) + halo + 1)
        py0, py1 = max(0, int(ys[0]) - halo), min(pny, int(ys[-1]) + halo + 1)
        pz0, pz1 = max(0, int(zs[0]) - halo), min(pnz, int(zs[-1]) + halo + 1)

        sm = gaussian_filter(
            hit[px0:px1, py0:py1, pz0:pz1].astype(np.float32),
            sigma=sig,
            mode="constant",
            cval=0.0,
        )
        # Overlap between filtered box [px0..px1) and closed cell [pad_lo..pad_lo+cell_n)
        cx0 = max(px0, pad_lo)
        cx1 = min(px1, pad_lo + cell_nx)
        cy0 = max(py0, pad_lo)
        cy1 = min(py1, pad_lo + cell_ny)
        cz0 = max(pz0, pad_lo)
        cz1 = min(pz1, pad_lo + cell_nz)
        if cx1 <= cx0 or cy1 <= cy0 or cz1 <= cz0:
            continue
        probs[
            idx,
            cx0 - pad_lo : cx1 - pad_lo,
            cy0 - pad_lo : cy1 - pad_lo,
            cz0 - pad_lo : cz1 - pad_lo,
        ] = sm[
            cx0 - px0 : cx1 - px0,
            cy0 - py0 : cy1 - py0,
            cz0 - pz0 : cz1 - pz0,
        ]
        bboxes[idx] = (
            cx0 - pad_lo,
            cx1 - pad_lo,
            cy0 - pad_lo,
            cy1 - pad_lo,
            cz0 - pad_lo,
            cz1 - pad_lo,
        )

    try:
        inv_lat = np.linalg.inv(lat)
    except np.linalg.LinAlgError:
        return _extract_basin_boundary_quads_smooth_fallback(
            lbl, img, lat, vac, smooth=smooth, smooth_iterations=smooth_iterations
        )

    shape_f = np.array([nx, ny, nz], dtype=np.float64)
    all_v: list[NDArray[np.float32]] = []
    all_n: list[NDArray[np.float32]] = []
    all_i: list[NDArray[np.uint32]] = []
    v_offset = 0
    iters = max(0, int(smooth_iterations)) if smooth else 0

    for idx in range(k_count):
        bb = bboxes[idx]
        if bb is None:
            continue
        x0, x1, y0, y1, z0, z1 = bb
        x0, x1 = max(0, x0 - 1), min(cell_nx, x1 + 1)
        y0, y1 = max(0, y0 - 1), min(cell_ny, y1 + 1)
        z0, z1 = max(0, z0 - 1), min(cell_nz, z1 + 1)

        # Only regions whose filtered bbox overlaps this ROI can compete here
        overlapping = [
            j
            for j in range(k_count)
            if j != idx
            and bboxes[j] is not None
            and bboxes[j][0] < x1
            and bboxes[j][1] > x0
            and bboxes[j][2] < y1
            and bboxes[j][3] > y0
            and bboxes[j][4] < z1
            and bboxes[j][5] > z0
        ]
        if not overlapping:
            continue

        others = np.full((x1 - x0, y1 - y0, z1 - z0), -1.0, dtype=np.float32)
        for j in overlapping:
            np.maximum(others, probs[j, x0:x1, y0:y1, z0:z1], out=others)
        diff = probs[idx, x0:x1, y0:y1, z0:z1] - others
        if float(diff.min()) >= 0.0 or float(diff.max()) <= 0.0:
            continue

        verts, _, indices = extract_isosurface(
            field=diff,
            iso_value=0.0,
            lattice=lat,
            full_shape=full_shape,
            origin=(x0, y0, z0),
            periodic_pad=False,
            smooth=smooth and iters > 0,
            smooth_iterations=iters,
            cap_boundary=False,
        )
        if len(verts) == 0 or len(indices) == 0:
            continue

        tris = indices.reshape(-1, 3)
        cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) * (
            1.0 / 3.0
        )
        fc = np.clip(cents.astype(np.float64) @ inv_lat, 0.0, 1.0)
        coords = (fc * shape_f).T  # shape (3, n_tris)
        # Keep triangle only for the smallest region index in the top-2 pair
        # (no higher-probability competitor > idx if a lower-index competitor beats us)
        comp_ids = [idx] + overlapping
        pv = np.empty((len(comp_ids), len(tris)), dtype=np.float32)
        for pos, j in enumerate(comp_ids):
            pv[pos] = map_coordinates(probs[j], coords, order=1, mode="nearest")
        top2_pos = np.argpartition(pv, -2, axis=0)[-2:]
        ids_arr = np.asarray(comp_ids, dtype=np.int32)
        keep = np.minimum(ids_arr[top2_pos[0]], ids_arr[top2_pos[1]]) == idx
        tris = tris[keep]
        if len(tris) == 0:
            continue

        v_sub, n_sub, i_sub = _compact_mesh_subset(verts, tris)
        all_v.append(v_sub)
        all_n.append(n_sub)
        all_i.append(i_sub + np.uint32(v_offset))
        v_offset += len(v_sub)

    if not all_v:
        empty_v = np.empty((0, 3), dtype=np.float32)
        return empty_v, empty_v.copy(), np.empty(0, dtype=np.uint32)
    return np.vstack(all_v), np.vstack(all_n), np.concatenate(all_i)
