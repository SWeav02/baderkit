# -*- coding: utf-8 -*-
import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray


def get_lowest_uint(max_value):
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
        if np.iinfo(dtype).max > max_value:
            break
    return dtype


def get_lowest_int(max_value):
    for dtype in (np.int8, np.int16, np.int32, np.int64):
        if np.iinfo(dtype).max > max_value:
            break
    return dtype


@njit(cache=True, inline="always")
def get_norm(i, j, k):
    return math.sqrt(i * i + j * j + k * k)


@njit(cache=True, inline="always")
def dist(p1, p2):
    x, y, z = p1
    x1, y1, z1 = p2
    return get_norm(x1 - x, y1 - y, z1 - z)


@njit(inline="always", cache=True)
def wrap_point(i, j, k, nx, ny, nz):
    if i < 0:
        i += nx
    elif i >= nx:
        i -= nx

    if j < 0:
        j += ny
    elif j >= ny:
        j -= ny

    if k < 0:
        k += nz
    elif k >= nz:
        k -= nz

    return i, j, k


@njit(inline="always", cache=True)
def wrap_point_w_shift(i, j, k, nx, ny, nz):
    si = 0
    sj = 0
    sk = 0

    if i < 0:
        i += nx
        si = -1
    elif i >= nx:
        i -= nx
        si = 1

    if j < 0:
        j += ny
        sj = -1
    elif j >= ny:
        j -= ny
        sj = 1

    if k < 0:
        k += nz
        sk = -1
    elif k >= nz:
        k -= nz
        sk = 1

    return i, j, k, si, sj, sk


@njit(fastmath=True, inline="always", cache=True)
def flat_to_coords(idx, ny_nz, nz):
    i = idx // ny_nz
    rem = idx - i * ny_nz
    j = rem // nz
    k = rem - j * nz
    return i, j, k


@njit(fastmath=True, inline="always", cache=True)
def coords_to_flat(i, j, k, ny_nz, nz):
    return i * ny_nz + j * nz + k


@njit(parallel=True, cache=True)
def masked_sum(data: NDArray[np.float64], mask: NDArray[np.bool_]) -> float:
    """Sum entries of a 3D array where mask is True without allocating a 1D copy."""
    nx, ny, nz = data.shape
    slice_sums = np.zeros(nx, dtype=np.float64)
    for i in prange(nx):
        s = 0.0
        for j in range(ny):
            for k in range(nz):
                if mask[i, j, k]:
                    s += data[i, j, k]
        slice_sums[i] = s
    total = 0.0
    for i in range(nx):
        total += slice_sums[i]
    return total


@njit(fastmath=True, cache=True)
def merge_frac_coords(frac_coords):
    total0 = 0.0
    total1 = 0.0
    total2 = 0.0
    count = 0

    ref0 = 0.0
    ref1 = 0.0
    ref2 = 0.0
    ref_set = False

    for c0, c1, c2 in frac_coords:
        if not ref_set:
            ref0, ref1, ref2 = c0, c1, c2
            ref_set = True

        un0 = c0 - round(c0 - ref0)
        un1 = c1 - round(c1 - ref1)
        un2 = c2 - round(c2 - ref2)

        total0 += un0
        total1 += un1
        total2 += un2
        count += 1

    if count == 1:
        return np.array((ref0 % 1.0, ref1 % 1.0, ref2 % 1.0), dtype=np.float64)

    avg0 = round(total0 / count, 12) % 1.0
    avg1 = round(total1 / count, 12) % 1.0
    avg2 = round(total2 / count, 12) % 1.0
    return np.array((avg0, avg1, avg2), dtype=np.float64)


@njit(fastmath=True, cache=True)
def merge_frac_coords_weighted(
    frac_coords,
    values,
    ref_coord=None,
    wrap=True,
):
    val_sum = values.sum()
    inv_sum = 1.0 / val_sum

    total0 = 0.0
    total1 = 0.0
    total2 = 0.0

    if ref_coord is None:
        ref0 = 0.0
        ref1 = 0.0
        ref2 = 0.0
        ref_set = False
    else:
        ref0 = ref_coord[0]
        ref1 = ref_coord[1]
        ref2 = ref_coord[2]
        ref_set = True

    for idx in range(len(frac_coords)):
        c0 = frac_coords[idx, 0]
        c1 = frac_coords[idx, 1]
        c2 = frac_coords[idx, 2]
        weight = values[idx] * inv_sum

        if not ref_set:
            ref0, ref1, ref2 = c0, c1, c2
            ref_set = True

        un0 = c0 - round(c0 - ref0)
        un1 = c1 - round(c1 - ref1)
        un2 = c2 - round(c2 - ref2)

        total0 += un0 * weight
        total1 += un1 * weight
        total2 += un2 * weight

    if wrap:
        return np.array((total0 % 1.0, total1 % 1.0, total2 % 1.0), dtype=np.float64)
    return np.array((total0, total1, total2), dtype=np.float64)


@njit(cache=True)
def get_transforms_in_radius(
    r: float,
    nx,
    ny,
    nz,
    lattice_matrix: NDArray,
):
    """
    Generates all transforms within a radius r for a given grid. Results are sorted
    by distance.
    """
    shape = (nx, ny, nz)
    a1, a2, a3 = lattice_matrix

    f1 = r / np.linalg.norm(a1)
    f2 = r / np.linalg.norm(a2)
    f3 = r / np.linalg.norm(a3)
    nmax = np.ceil(np.array((f1 * nx, f2 * ny, f3 * nz))).astype(np.int64)

    grid2cart = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            grid2cart[i, j] = lattice_matrix[i, j] / shape[i]

    offsets = []
    dists = []

    for i in range(-nmax[0], nmax[0] + 1):
        for j in range(-nmax[1], nmax[1] + 1):
            for k in range(-nmax[2], nmax[2] + 1):
                ci = i * grid2cart[0, 0] + j * grid2cart[1, 0] + k * grid2cart[2, 0]
                cj = i * grid2cart[0, 1] + j * grid2cart[1, 1] + k * grid2cart[2, 1]
                ck = i * grid2cart[0, 2] + j * grid2cart[1, 2] + k * grid2cart[2, 2]

                d = math.sqrt(ci * ci + cj * cj + ck * ck)
                d = round(d, 12)

                if d <= r:
                    dists.append(d)
                    offsets.append((i, j, k))
    offsets = np.array(offsets, dtype=np.int32)
    dists = np.array(dists, dtype=np.float64)

    sorted_indices = np.argsort(dists)
    return offsets[sorted_indices], dists[sorted_indices]


@njit(cache=True)
def get_transforms_in_voxels(
    r: int,
    nx,
    ny,
    nz,
    lattice_matrix: NDArray,
):
    """Generates all transforms within the voxel neighborhood."""
    r = int(r)
    num_trans = (r * 2 + 1) ** 3 - 1
    transforms = np.empty((num_trans, 3), dtype=np.int64)
    dists = np.empty(num_trans, dtype=np.float64)

    g00 = lattice_matrix[0, 0] / nx
    g01 = lattice_matrix[0, 1] / nx
    g02 = lattice_matrix[0, 2] / nx
    g10 = lattice_matrix[1, 0] / ny
    g11 = lattice_matrix[1, 1] / ny
    g12 = lattice_matrix[1, 2] / ny
    g20 = lattice_matrix[2, 0] / nz
    g21 = lattice_matrix[2, 1] / nz
    g22 = lattice_matrix[2, 2] / nz

    idx = 0
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                ci = i * g00 + j * g10 + k * g20
                cj = i * g01 + j * g11 + k * g21
                ck = i * g02 + j * g12 + k * g22
                transforms[idx, 0] = i
                transforms[idx, 1] = j
                transforms[idx, 2] = k
                dists[idx] = math.sqrt(ci * ci + cj * cj + ck * ck)
                idx += 1
    return transforms, dists
