# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange

from baderkit.global_numba.basic import coords_to_flat, flat_to_coords
from baderkit.global_numba.union_find import find_root, union

# Full 26-neighborhood (excluding (0,0,0))
NEIGHBOR_TRANSFORMS = np.array(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == dy == dz == 0)
    ],
    dtype=np.int8,
)

# Only the 3 positive axes are needed when iterating in forward order
POS_FACE_TRANSFORMS = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ],
    dtype=np.int8,
)


###############################################################################
# Betti Numbers on Mask
###############################################################################


@njit(cache=True)
def get_betti2(vol):
    nx, ny, nz = vol.shape
    num_vol = nx * ny * nz
    ny_nz = ny * nz

    flat_vol = vol.ravel()
    labels = np.arange(num_vol, dtype=np.uint32)
    no_vol = True

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if vol[i, j, k]:
                    no_vol = False
                    continue
                flat_idx = coords_to_flat(i, j, k, ny_nz, nz)
                if i + 1 < nx and not vol[i + 1, j, k]:
                    union(labels, labels[flat_idx], labels[flat_idx + ny_nz])
                if j + 1 < ny and not vol[i, j + 1, k]:
                    union(labels, labels[flat_idx], labels[flat_idx + nz])
                if k + 1 < nz and not vol[i, j, k + 1]:
                    union(labels, labels[flat_idx], labels[flat_idx + 1])

    if no_vol:
        return 0, np.zeros(num_vol, dtype=np.uint32)

    roots = np.empty(num_vol, dtype=np.uint32)
    n_empty_roots = 0
    for idx in range(num_vol):
        if flat_vol[idx]:
            roots[idx] = num_vol
        else:
            r = find_root(labels, labels[idx])
            roots[idx] = r
            if r == idx:
                n_empty_roots += 1

    # Subtract 1 for the outer boundary component (connected to box edges)
    return n_empty_roots - 1, roots


###############################################################################
# Betti Numbers Scanning Through Values
###############################################################################


@njit(cache=True, inline="always")
def euler_delta(active, i, j, k, nx, ny, nz, ny_nz):
    """
    Exact local Euler characteristic change for activating voxel (i, j, k)
    with periodic neighbor sampling (mathematically identical to
    chi(3x3x3_after) - chi(3x3x3_before), computed strictly on cells incident
    to the center cube).
    """
    im = i - 1 if i > 0 else nx - 1
    ip = i + 1 if i + 1 < nx else 0
    jm = j - 1 if j > 0 else ny - 1
    jp = j + 1 if j + 1 < ny else 0
    km = k - 1 if k > 0 else nz - 1
    kp = k + 1 if k + 1 < nz else 0

    im_o = im * ny_nz
    i0_o = i * ny_nz
    ip_o = ip * ny_nz
    jm_o = jm * nz
    j0_o = j * nz
    jp_o = jp * nz

    # 26 neighbors in 3x3x3 stencil
    n000 = active[im_o + jm_o + km] != 0
    n001 = active[im_o + jm_o + k] != 0
    n002 = active[im_o + jm_o + kp] != 0
    n010 = active[im_o + j0_o + km] != 0
    n011 = active[im_o + j0_o + k] != 0
    n012 = active[im_o + j0_o + kp] != 0
    n020 = active[im_o + jp_o + km] != 0
    n021 = active[im_o + jp_o + k] != 0
    n022 = active[im_o + jp_o + kp] != 0

    n100 = active[i0_o + jm_o + km] != 0
    n101 = active[i0_o + jm_o + k] != 0
    n102 = active[i0_o + jm_o + kp] != 0
    n110 = active[i0_o + j0_o + km] != 0
    n112 = active[i0_o + j0_o + kp] != 0
    n120 = active[i0_o + jp_o + km] != 0
    n121 = active[i0_o + jp_o + k] != 0
    n122 = active[i0_o + jp_o + kp] != 0

    n200 = active[ip_o + jm_o + km] != 0
    n201 = active[ip_o + jm_o + k] != 0
    n202 = active[ip_o + jm_o + kp] != 0
    n210 = active[ip_o + j0_o + km] != 0
    n211 = active[ip_o + j0_o + k] != 0
    n212 = active[ip_o + j0_o + kp] != 0
    n220 = active[ip_o + jp_o + km] != 0
    n221 = active[ip_o + jp_o + k] != 0
    n222 = active[ip_o + jp_o + kp] != 0

    # New faces (6): not present iff face-adjacent neighbor is inactive
    dn2 = (not n011) + (not n211) + (not n101) + (not n121) + (not n110) + (not n112)

    # New edges (12): not present iff all 3 other cubes sharing edge are inactive
    dn1 = (
        # x-parallel edges
        (not (n101 or n110 or n100))
        + (not (n101 or n112 or n102))
        + (not (n121 or n110 or n120))
        + (not (n121 or n112 or n122))
        # y-parallel edges
        + (not (n011 or n110 or n010))
        + (not (n011 or n112 or n012))
        + (not (n211 or n110 or n210))
        + (not (n211 or n112 or n212))
        # z-parallel edges
        + (not (n011 or n101 or n001))
        + (not (n011 or n121 or n021))
        + (not (n211 or n101 or n201))
        + (not (n211 or n121 or n221))
    )

    # New vertices (8): not present iff all 7 other cubes sharing vertex are inactive
    dn0 = (
        (not (n000 or n001 or n010 or n011 or n100 or n101 or n110))
        + (not (n002 or n001 or n012 or n011 or n102 or n101 or n112))
        + (not (n020 or n021 or n010 or n011 or n120 or n121 or n110))
        + (not (n022 or n021 or n012 or n011 or n122 or n121 or n112))
        + (not (n200 or n201 or n210 or n211 or n100 or n101 or n110))
        + (not (n202 or n201 or n212 or n211 or n102 or n101 or n112))
        + (not (n220 or n221 or n210 or n211 or n120 or n121 or n110))
        + (not (n222 or n221 or n212 or n211 or n122 or n121 or n112))
    )

    # dn3 = 1
    return dn0 - dn1 + dn2 - 1


@njit(cache=True)
def get_betti0_and_chi_scanning(flat_data, flat_indices, vol_num, nx, ny, nz):
    ny_nz = ny * nz
    n_active = flat_indices.size

    active = np.zeros(vol_num, np.uint8)
    labels = np.arange(vol_num, dtype=np.uint32)

    b0 = 0
    chi = 0

    values = np.empty(n_active, np.float64)
    bettis = np.empty(n_active, np.int32)
    chis = np.empty(n_active, np.int32)
    m = 0
    val = np.inf
    for pos in range(n_active):
        idx = flat_indices[pos]
        prev_val = val
        b0 += 1
        val = flat_data[idx]

        i, j, k = flat_to_coords(idx, ny_nz, nz)
        chi += euler_delta(active, i, j, k, nx, ny, nz, ny_nz)
        active[idx] = 1

        for t in range(26):
            ni = i + NEIGHBOR_TRANSFORMS[t, 0]
            nj = j + NEIGHBOR_TRANSFORMS[t, 1]
            nk = k + NEIGHBOR_TRANSFORMS[t, 2]
            if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                nidx = coords_to_flat(ni, nj, nk, ny_nz, nz)
                if active[nidx]:
                    r1 = find_root(labels, idx)
                    r2 = find_root(labels, nidx)
                    if r1 != r2:
                        union(labels, r1, r2)
                        b0 -= 1
        if val != prev_val:
            values[m] = val
            bettis[m] = b0
            chis[m] = chi
            m += 1
        else:
            bettis[m - 1] = b0
            chis[m - 1] = chi

    return bettis[:m], chis[:m], values[:m]


@njit(cache=True)
def get_betti2_scanning(vol, order, flat_vol, flat_data, vol_num, nx, ny, nz):
    ny_nz = ny * nz
    n_active = order.size

    b2, labels = get_betti2(vol)
    for pos in range(n_active):
        idx = order[pos]
        labels[idx] = idx

    active = ~flat_vol

    values = np.empty(n_active + 1, np.float64)
    bettis = np.empty(n_active + 1, np.int32)
    val = flat_data[order[0]]
    values[0] = val
    bettis[0] = b2
    m = 1

    for pos in range(n_active):
        idx = order[pos]
        prev_val = val
        active[idx] = True
        b2 += 1
        val = flat_data[idx]

        i, j, k = flat_to_coords(idx, ny_nz, nz)
        if i + 1 < nx and active[idx + ny_nz]:
            r1 = find_root(labels, idx)
            r2 = find_root(labels, idx + ny_nz)
            if r1 != r2:
                union(labels, r1, r2)
                b2 -= 1
        if i > 0 and active[idx - ny_nz]:
            r1 = find_root(labels, idx)
            r2 = find_root(labels, idx - ny_nz)
            if r1 != r2:
                union(labels, r1, r2)
                b2 -= 1
        if j + 1 < ny and active[idx + nz]:
            r1 = find_root(labels, idx)
            r2 = find_root(labels, idx + nz)
            if r1 != r2:
                union(labels, r1, r2)
                b2 -= 1
        if j > 0 and active[idx - nz]:
            r1 = find_root(labels, idx)
            r2 = find_root(labels, idx - nz)
            if r1 != r2:
                union(labels, r1, r2)
                b2 -= 1
        if k + 1 < nz and active[idx + 1]:
            r1 = find_root(labels, idx)
            r2 = find_root(labels, idx + 1)
            if r1 != r2:
                union(labels, r1, r2)
                b2 -= 1
        if k > 0 and active[idx - 1]:
            r1 = find_root(labels, idx)
            r2 = find_root(labels, idx - 1)
            if r1 != r2:
                union(labels, r1, r2)
                b2 -= 1

        if val != prev_val:
            values[m] = val
            bettis[m] = b2
            m += 1
        else:
            bettis[m - 1] = b2

    return bettis[:m], values[:m]


@njit(cache=True)
def get_betti_numbers_scanning(vol, flat_vol, flat_data, flat_indices, use_minima):
    nx, ny, nz = vol.shape
    vol_num = nx * ny * nz

    if use_minima:
        flat_indices_rev = np.flip(flat_indices)
    else:
        flat_indices_rev = flat_indices
        flat_indices = np.flip(flat_indices_rev)

    b0s, chis, b0_vals = get_betti0_and_chi_scanning(
        flat_data, flat_indices, vol_num, nx, ny, nz
    )
    b2s, b2_vals = get_betti2_scanning(
        vol, flat_indices_rev, flat_vol, flat_data, vol_num, nx, ny, nz
    )

    all_vals = np.unique(np.concatenate((b0_vals, b2_vals)))
    if use_minima:
        all_vals = np.flip(all_vals)
        b2s = np.flip(b2s)
        b2_vals = np.flip(b2_vals)
    else:
        b0_vals = np.flip(b0_vals)
        chis = np.flip(chis)
        b0s = np.flip(b0s)

    b0_idx = np.clip(np.searchsorted(b0_vals, all_vals, side="left"), 0, len(b0s) - 1)
    b2_idx = np.clip(np.searchsorted(b2_vals, all_vals, side="left"), 0, len(b2s) - 1)

    betti_type = 0
    best_val = all_vals[0]
    for p in range(all_vals.size):
        b0 = int(b0s[b0_idx[p]])
        b2 = int(b2s[b2_idx[p]])
        chi = int(chis[b0_idx[p]])
        b1 = b0 + b2 - chi
        if b0 == 1 and b1 == 0 and b2 == 1:
            betti_type = 2
            best_val = all_vals[p]
            break
        elif b0 == 1 and b1 == 1 and b2 == 0 and betti_type == 0:
            betti_type = 1
            best_val = all_vals[p]

    if betti_type == 2:
        return 1, 0, 1, best_val
    elif betti_type == 1:
        return 1, 1, 0, best_val
    return 1, 0, 0, best_val


@njit(parallel=True, cache=True)
def get_all_betti_numbers_scanning(groups, group_vals, data, use_minima):
    shape = np.array(data.shape, dtype=np.int64)
    sx, sy, sz = shape[0], shape[1], shape[2]
    betti_nums = np.empty((len(groups), 3), dtype=np.uint16)
    best_vals = group_vals.copy()

    for group_idx in prange(len(groups)):
        group = groups[group_idx]
        n_grp = len(group)
        if n_grp <= 2:
            betti_nums[group_idx] = (1, 0, 0)
            continue

        frac_coords = group / shape
        ref = frac_coords[0]
        d = frac_coords - ref
        d -= np.round(d)
        coords = np.round((ref + d) * shape).astype(np.int16)

        min0 = coords[0, 0]
        min1 = coords[0, 1]
        min2 = coords[0, 2]
        max0 = min0
        max1 = min1
        max2 = min2
        for p in range(1, n_grp):
            c0, c1, c2 = coords[p, 0], coords[p, 1], coords[p, 2]
            if c0 < min0:
                min0 = c0
            elif c0 > max0:
                max0 = c0
            if c1 < min1:
                min1 = c1
            elif c1 > max1:
                max1 = c1
            if c2 < min2:
                min2 = c2
            elif c2 > max2:
                max2 = c2

        bi = int(max0 - min0) + 3
        bj = int(max1 - min1) + 3
        bk = int(max2 - min2) + 3
        vol = np.zeros((bi, bj, bk), dtype=np.bool_)
        vol_data = np.zeros((bi, bj, bk), dtype=np.float64)

        for p in range(n_grp):
            c0 = coords[p, 0]
            c1 = coords[p, 1]
            c2 = coords[p, 2]
            ii = int(c0 - min0) + 1
            jj = int(c1 - min1) + 1
            kk = int(c2 - min2) + 1
            vol[ii, jj, kk] = True
            vol_data[ii, jj, kk] = data[c0 % sx, c1 % sy, c2 % sz]

        flat_vol = vol.ravel()
        flat_data = vol_data.ravel()
        flat_indices = np.empty(n_grp, dtype=np.int64)
        flat_vals = np.empty(n_grp, dtype=np.float64)
        pos = 0
        for f_idx in range(flat_vol.size):
            if flat_vol[f_idx]:
                flat_indices[pos] = f_idx
                flat_vals[pos] = flat_data[f_idx]
                pos += 1
        ordered = np.argsort(flat_vals[:pos])
        sorted_indices = flat_indices[:pos][ordered]

        b0, b1, b2, val = get_betti_numbers_scanning(
            vol,
            flat_vol,
            flat_data,
            sorted_indices,
            use_minima,
        )
        betti_nums[group_idx, 0] = b0
        betti_nums[group_idx, 1] = b1
        betti_nums[group_idx, 2] = b2
        best_vals[group_idx] = val

    return betti_nums, best_vals
