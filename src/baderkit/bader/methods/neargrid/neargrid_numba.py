# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import (
    coords_to_flat,
    wrap_point,
    wrap_point_w_shift,
)
from baderkit.global_numba.basins import get_best_neighbor_with_shift
from baderkit.global_numba.transforms import IMAGE_TO_INT


@njit(cache=True, inline="always")
def get_gradient(
    data: NDArray[np.float64],
    i: int,
    j: int,
    k: int,
    dir2lat: NDArray[np.float64],
    use_minima: bool = False,
):
    nx, ny, nz = data.shape
    charge000 = data[i, j, k]
    if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
        charge001 = data[i, j, k + 1]
        charge00_1 = data[i, j, k - 1]
        charge010 = data[i, j + 1, k]
        charge0_10 = data[i, j - 1, k]
        charge100 = data[i + 1, j, k]
        charge_100 = data[i - 1, j, k]
    else:
        im1 = i - 1 if i > 0 else nx - 1
        ip1 = i + 1 if i + 1 < nx else 0
        jm1 = j - 1 if j > 0 else ny - 1
        jp1 = j + 1 if j + 1 < ny else 0
        km1 = k - 1 if k > 0 else nz - 1
        kp1 = k + 1 if k + 1 < nz else 0
        charge001 = data[i, j, kp1]
        charge00_1 = data[i, j, km1]
        charge010 = data[i, jp1, k]
        charge0_10 = data[i, jm1, k]
        charge100 = data[ip1, j, k]
        charge_100 = data[im1, j, k]

    gi = (charge100 - charge_100) / 2.0
    gj = (charge010 - charge0_10) / 2.0
    gk = (charge001 - charge00_1) / 2.0

    if charge100 <= charge000 and charge_100 <= charge000:
        gi = 0.0
    if charge010 <= charge000 and charge0_10 <= charge000:
        gj = 0.0
    if charge001 <= charge000 and charge00_1 <= charge000:
        gk = 0.0

    # convert to direct
    # NOTE: Doing this rather than the original car2lat with two np.dot operations
    # saves about half the time.
    r0 = dir2lat[0, 0] * gi + dir2lat[0, 1] * gj + dir2lat[0, 2] * gk
    r1 = dir2lat[1, 0] * gi + dir2lat[1, 1] * gj + dir2lat[1, 2] * gk
    r2 = dir2lat[2, 0] * gi + dir2lat[2, 1] * gj + dir2lat[2, 2] * gk

    # if finding minima, flip the sign
    if use_minima:
        r0 = -r0
        r1 = -r1
        r2 = -r2

    return r0, r1, r2


# NOTE
# This is an alternative method for calculating the gradient that uses all of
# the neighbors for each grid point to get an overdetermined system with improved
# sampling. I didn't find it made a big difference.
@njit(cache=True, inline="always")
def get_gradient_overdetermined(
    data,
    i,
    j,
    k,
    vox_transforms,
    transform_dists,
    car2lat,
    inv_norm_cart_trans,
    use_minima: bool = False,
):
    nx, ny, nz = data.shape
    # Value at the central point
    point_value = data[i, j, k]
    # Number of neighbor displacements/transforms
    num_transforms = len(vox_transforms)

    # Accumulate directly into 3 scalars (zero heap allocation)
    ti = 0.0
    tj = 0.0
    tk = 0.0
    for trans_idx in range(num_transforms):
        x, y, z = vox_transforms[trans_idx]
        ui, uj, uk = wrap_point(i + x, j + y, k + z, nx, ny, nz)
        li, lj, lk = wrap_point(i - x, j - y, k - z, nx, ny, nz)
        upper_value = data[ui, uj, uk]
        lower_value = data[li, lj, lk]
        if lower_value > point_value or upper_value > point_value:
            diff = (upper_value - lower_value) / (2.0 * transform_dists[trans_idx])
            ti += inv_norm_cart_trans[0, trans_idx] * diff
            tj += inv_norm_cart_trans[1, trans_idx] * diff
            tk += inv_norm_cart_trans[2, trans_idx] * diff
    # Convert Cartesian gradient to fractional (lattice) coordinates
    ti_new = car2lat[0, 0] * ti + car2lat[0, 1] * tj + car2lat[0, 2] * tk
    tj_new = car2lat[1, 0] * ti + car2lat[1, 1] * tj + car2lat[1, 2] * tk
    tk_new = car2lat[2, 0] * ti + car2lat[2, 1] * tj + car2lat[2, 2] * tk

    ti, tj, tk = ti_new, tj_new, tk_new

    if use_minima:
        ti = -ti
        tj = -tj
        tk = -tk

    return ti, tj, tk


# NOTE: I used to calculate and store the ongrid steps and delta rs in this first
# method rather than just the gradient. This was a tiny bit faster but not worth
# the extra memory usage in my opinion. - S. Weaver
@njit(cache=True, parallel=True)
def get_gradient_pointers_simple(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    images: NDArray[np.int64],
    dir2lat: NDArray[np.float64],
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    vacuum_mask: NDArray[np.bool_],
    extrema_mask: NDArray[np.bool_],
    use_minima: bool = False,
):
    """
    Calculates the ongrid steps and delta r at each point in the grid

    Parameters
    ----------
    data : NDArray[np.float64]
        A 3D grid of values for each point.
    labels : NDArray[np.int64]
        A 1D grid with extrema assignments
    images : NDArray[np.int64]
        A Nx3 array of images tracking cycles around periodic edges
    dir2lat : NDArray[np.float64]
        A matrix for converting from direct coordinates to lattice coords
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    neighbor_dists : NDArray[np.float64]
        The distance to each neighboring voxel.
    vacuum_mask : NDArray[np.bool_]
        A 3D array representing the location of the vacuum.
    extrema_mask : NDArray[np.bool_]
        A 3D array representing the location of local extrema in the grid
    use_minima : bool, optional
        Whether or not to use the negative of the gradient to move towards
        minima

    Returns
    -------
    pointers : NDArray[np.int64]
        A 3D array where each entry is the index of the neighbor that is most
        along the gradient. A value of -1 indicates a vacuum point.
    gradients : NDArray[np.float32]
        A 4D array where gradients[i,j,k] returns the gradient at point (i,j,k)
    extrema_mask : NDArray[np.bool_]
        A 3D array that is True at extrema

    """
    nx, ny, nz = data.shape
    ny_nz = ny * nz
    # Create a new array for storing gradients
    # NOTE: I would even do a float16 here but numba doesn't support it. I doubt
    # we need the accuracy.
    gradients = np.empty((nx, ny, nz, 3), dtype=np.float32)
    mult = -1 if use_minima else 1
    for i in prange(nx):
        i_off = i * ny_nz
        for j in range(ny):
            ij_off = i_off + j * nz
            for k in range(nz):
                if vacuum_mask[i, j, k] or extrema_mask[i, j, k]:
                    continue
                gi, gj, gk = get_gradient(
                    data=data,
                    i=i,
                    j=j,
                    k=k,
                    dir2lat=dir2lat,
                    use_minima=use_minima,
                )
                max_grad = max(abs(gi), abs(gj), abs(gk))
                flat_idx = ij_off + k
                if max_grad < 1e-30:
                    si, sj, sk, ni, nj, nk, wi, wj, wk = get_best_neighbor_with_shift(
                        data=data,
                        i=i,
                        j=j,
                        k=k,
                        neighbor_transforms=neighbor_transforms,
                        neighbor_dists=neighbor_dists,
                        use_minima=use_minima,
                    )
                    gradients[i, j, k, 0] = si
                    gradients[i, j, k, 1] = sj
                    gradients[i, j, k, 2] = sk
                    labels[flat_idx] = coords_to_flat(ni, nj, nk, ny_nz, nz)
                    images[flat_idx, 0] = wi
                    images[flat_idx, 1] = wj
                    images[flat_idx, 2] = wk
                    continue
                gi /= max_grad
                gj /= max_grad
                gk /= max_grad
                pi, pj, pk = round(gi), round(gj), round(gk)
                ni, nj, nk, wi, wj, wk = wrap_point_w_shift(
                    i + pi, j + pj, k + pk, nx, ny, nz
                )
                if mult * data[i, j, k] >= mult * data[ni, nj, nk]:
                    gi, gj, gk, ni, nj, nk, wi, wj, wk = get_best_neighbor_with_shift(
                        data=data,
                        i=i,
                        j=j,
                        k=k,
                        neighbor_transforms=neighbor_transforms,
                        neighbor_dists=neighbor_dists,
                        use_minima=use_minima,
                    )
                gradients[i, j, k, 0] = gi
                gradients[i, j, k, 1] = gj
                gradients[i, j, k, 2] = gk
                labels[flat_idx] = coords_to_flat(ni, nj, nk, ny_nz, nz)
                images[flat_idx, 0] = wi
                images[flat_idx, 1] = wj
                images[flat_idx, 2] = wk

    return labels, images, gradients


# NOTE: This is an alternative method that calculates the gradient using all
# 26 neighbors rather than just the 6 face sharing ones. I didn't find it to
# make an appreciable difference for NaCl or a rotated H2O molecule, but these
# were both on cubic grids, so it's possible it makes a bigger difference in
# more skewed systems.
@njit(cache=True, parallel=True)
def get_gradient_pointers_overdetermined(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    images: NDArray[np.int64],
    car2lat,
    inv_norm_cart_trans,
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    vacuum_mask: NDArray[np.bool_],
    extrema_mask: NDArray[np.bool_],
    use_minima: bool = False,
):
    """
    Calculates the ongrid steps and delta r at each point in the grid

    Parameters
    ----------
    data : NDArray[np.float64]
        A 3D grid of values for each point.
    labels : NDArray[np.int64]
        A 1D grid with extrema assignments
    images : NDArray[np.int64]
        A Nx3 array of images tracking cycles around periodic edges
    car2lat : NDArray[np.float64]
        A matrix for converting from cartesian coordinates to lattice coords
    inv_norm_cart_trans : NDArray[np.float64]
        pseudo inverse of normalized cartesian transforms to neighbors
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    neighbor_dists : NDArray[np.float64]
        The distance to each neighboring voxel.
    vacuum_mask : NDArray[np.bool_]
        A 3D array representing the location of the vacuum.
    extrema_mask : NDArray[np.bool_]
        A 3D array that is True at extrema
    use_minima : bool, optional
        Whether or not to use the negative of the gradient to move towards
        minima

    Returns
    -------
    pointers : NDArray[np.int64]
        A 3D array where each entry is the index of the neighbor that is most
        along the gradient. A value of -1 indicates a vacuum point.
    gradients : NDArray[np.float32]
        A 4D array where gradients[i,j,k] returns the gradient at point (i,j,k)
    extrema_mask : NDArray[np.bool_]
        A 3D array that is True at extrema

    """
    nx, ny, nz = data.shape
    ny_nz = ny * nz

    # Create a new array for storing gradients
    # NOTE: I would even do a float16 here but numba doesn't support it. I doubt
    # we need the accuracy.
    gradients = np.empty((nx, ny, nz, 3), dtype=np.float32)

    half_trans = neighbor_transforms[:13]
    half_dists = neighbor_dists[:13]
    mult = -1 if use_minima else 1
    for i in prange(nx):
        i_off = i * ny_nz
        for j in range(ny):
            ij_off = i_off + j * nz
            for k in range(nz):
                if vacuum_mask[i, j, k] or extrema_mask[i, j, k]:
                    continue
                flat_idx = ij_off + k
                gi, gj, gk = get_gradient_overdetermined(
                    data,
                    i,
                    j,
                    k,
                    vox_transforms=half_trans,
                    transform_dists=half_dists,
                    car2lat=car2lat,
                    inv_norm_cart_trans=inv_norm_cart_trans,
                    use_minima=use_minima,
                )
                max_grad = max(abs(gi), abs(gj), abs(gk))
                if max_grad < 1e-30:
                    si, sj, sk, ni, nj, nk, wi, wj, wk = get_best_neighbor_with_shift(
                        data=data,
                        i=i,
                        j=j,
                        k=k,
                        neighbor_transforms=neighbor_transforms,
                        neighbor_dists=neighbor_dists,
                        use_minima=use_minima,
                    )
                    gradients[i, j, k, 0] = si
                    gradients[i, j, k, 1] = sj
                    gradients[i, j, k, 2] = sk
                    labels[flat_idx] = coords_to_flat(ni, nj, nk, ny_nz, nz)
                    images[flat_idx, 0] = wi
                    images[flat_idx, 1] = wj
                    images[flat_idx, 2] = wk
                    continue
                gi /= max_grad
                gj /= max_grad
                gk /= max_grad
                pi, pj, pk = round(gi), round(gj), round(gk)
                ni, nj, nk, wi, wj, wk = wrap_point_w_shift(
                    i + pi, j + pj, k + pk, nx, ny, nz
                )
                if mult * data[i, j, k] >= mult * data[ni, nj, nk]:
                    _, _, _, ni, nj, nk, wi, wj, wk = get_best_neighbor_with_shift(
                        data=data,
                        i=i,
                        j=j,
                        k=k,
                        neighbor_transforms=neighbor_transforms,
                        neighbor_dists=neighbor_dists,
                        use_minima=use_minima,
                    )
                gradients[i, j, k, 0] = gi
                gradients[i, j, k, 1] = gj
                gradients[i, j, k, 2] = gk
                labels[flat_idx] = coords_to_flat(ni, nj, nk, ny_nz, nz)
                images[flat_idx, 0] = wi
                images[flat_idx, 1] = wj
                images[flat_idx, 2] = wk

    return labels, images, gradients


@njit(parallel=True, cache=True)
def _collect_true_coords(mask):
    nx, ny, nz = mask.shape
    row_counts = np.zeros(nx, dtype=np.int64)
    for i in prange(nx):
        c = 0
        for j in range(ny):
            for k in range(nz):
                if mask[i, j, k]:
                    c += 1
        row_counts[i] = c
    offsets = np.empty(nx, dtype=np.int64)
    total = 0
    for i in range(nx):
        offsets[i] = total
        total += row_counts[i]
    coords = np.empty((total, 3), dtype=np.int32)
    if total == 0:
        return coords
    for i in prange(nx):
        if row_counts[i] == 0:
            continue
        pos = offsets[i]
        for j in range(ny):
            for k in range(nz):
                if mask[i, j, k]:
                    coords[pos, 0] = i
                    coords[pos, 1] = j
                    coords[pos, 2] = k
                    pos += 1
    return coords


@njit(parallel=True, cache=True)
def refine_fast_neargrid(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    images: NDArray[np.int64],
    refinement_mask: NDArray[np.bool_],
    extrema_mask: NDArray[np.bool_],
    gradients: NDArray[np.float32],
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    vacuum_label: int,
    use_minima: bool = False,
):
    nx, ny, nz = data.shape
    ny_nz = ny * nz
    reassignments = 1
    while reassignments > 0:
        refinement_indices = _collect_true_coords(refinement_mask)
        n_ref = refinement_indices.shape[0]
        if n_ref == 0:
            break
        reassignments = 0
        failed = False
        for vox_idx in prange(n_ref):
            i = refinement_indices[vox_idx, 0]
            j = refinement_indices[vox_idx, 1]
            k = refinement_indices[vox_idx, 2]
            labels[i, j, k] = -abs(labels[i, j, k])
        for vox_idx in prange(n_ref):
            i = refinement_indices[vox_idx, 0]
            j = refinement_indices[vox_idx, 1]
            k = refinement_indices[vox_idx, 2]
            flat_idx = coords_to_flat(i, j, k, ny_nz, nz)
            label = abs(labels[i, j, k])
            mi = images[flat_idx, 0]
            mj = images[flat_idx, 1]
            mk = images[flat_idx, 2]
            image = IMAGE_TO_INT[mi, mj, mk]
            wi = wj = wk = 0
            tdi = tdj = tdk = 0.0
            ii, jj, kk = i, j, k
            # Fixed-capacity stack buffer avoids dynamic list allocation for typical paths
            path_cap = 64
            path_buf = np.empty(path_cap, dtype=np.int64)
            path_len = 0
            n = 0
            max_loops = 10000
            while n < max_loops:
                n += 1
                if extrema_mask[ii, jj, kk] or labels[ii, jj, kk] == vacuum_label:
                    refinement_mask[i, j, k] = False
                    current_label = abs(labels[ii, jj, kk])
                    current_idx = coords_to_flat(ii, jj, kk, ny_nz, nz)
                    wi += images[current_idx, 0]
                    wj += images[current_idx, 1]
                    wk += images[current_idx, 2]
                    current_image = IMAGE_TO_INT[wi, wj, wk]
                    if label != current_label or image != current_image:
                        reassignments += 1
                        for t in range(neighbor_transforms.shape[0]):
                            ni, nj, nk = wrap_point(
                                i + neighbor_transforms[t, 0],
                                j + neighbor_transforms[t, 1],
                                k + neighbor_transforms[t, 2],
                                nx,
                                ny,
                                nz,
                            )
                            if labels[ni, nj, nk] > 0:
                                refinement_mask[ni, nj, nk] = True
                    labels[i, j, k] = -current_label
                    images[flat_idx, 0] = wi
                    images[flat_idx, 1] = wj
                    images[flat_idx, 2] = wk
                    break

                current_index = coords_to_flat(ii, jj, kk, ny_nz, nz)
                if path_len == path_cap:
                    new_cap = path_cap * 2
                    new_buf = np.empty(new_cap, dtype=np.int64)
                    for p_idx in range(path_len):
                        new_buf[p_idx] = path_buf[p_idx]
                    path_buf = new_buf
                    path_cap = new_cap
                path_buf[path_len] = current_index
                path_len += 1

                gi = gradients[ii, jj, kk, 0]
                gj = gradients[ii, jj, kk, 1]
                gk = gradients[ii, jj, kk, 2]
                pi = round(gi)
                pj = round(gj)
                pk = round(gk)
                ni = ii + pi
                nj = jj + pj
                nk = kk + pk
                tdi += gi - pi
                tdj += gj - pj
                tdk += gk - pk
                ri = round(tdi)
                rj = round(tdj)
                rk = round(tdk)
                ni += ri
                nj += rj
                nk += rk
                tdi -= ri
                tdj -= rj
                tdk -= rk
                ni, nj, nk, si, sj, sk = wrap_point_w_shift(ni, nj, nk, nx, ny, nz)
                new_idx = coords_to_flat(ni, nj, nk, ny_nz, nz)
                in_path = False
                for p_idx in range(path_len):
                    if path_buf[p_idx] == new_idx:
                        in_path = True
                        break
                if in_path or labels[ni, nj, nk] == vacuum_label:
                    _, _, _, ni, nj, nk, si, sj, sk = get_best_neighbor_with_shift(
                        data=data,
                        i=ii,
                        j=jj,
                        k=kk,
                        neighbor_transforms=neighbor_transforms,
                        neighbor_dists=neighbor_dists,
                        use_minima=use_minima,
                    )
                    tdi = tdj = tdk = 0.0

                ii, jj, kk = ni, nj, nk
                wi += si
                wj += sj
                wk += sk
            if n == max_loops:
                failed = True
        assert not failed

    return labels, images
