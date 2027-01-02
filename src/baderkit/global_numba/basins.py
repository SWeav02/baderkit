# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import (
    coords_to_flat,
    wrap_point,
    wrap_point_w_shift,
)
from baderkit.global_numba.transforms import IMAGE_TO_INT, INT_TO_IMAGE

###############################################################################
# Neighbor Finding Methods
###############################################################################


@njit(cache=True, inline="always")
def get_best_neighbor(
    data: NDArray[np.float64],
    i: np.int64,
    j: np.int64,
    k: np.int64,
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    use_minima: bool = False,
):
    nx, ny, nz = data.shape
    base = data[i, j, k]
    best = 0.0
    bti = btj = btk = 0
    bni = i
    bnj = j
    bnk = k
    n_trans = neighbor_transforms.shape[0]
    for t in range(n_trans):
        si = neighbor_transforms[t, 0]
        sj = neighbor_transforms[t, 1]
        sk = neighbor_transforms[t, 2]
        dist = neighbor_dists[t]
        ii = i + si
        while ii < 0:
            ii += nx
        while ii >= nx:
            ii -= nx
        jj = j + sj
        while jj < 0:
            jj += ny
        while jj >= ny:
            jj -= ny
        kk = k + sk
        while kk < 0:
            kk += nz
        while kk >= nz:
            kk -= nz
        if use_minima:
            diff = (base - data[ii, jj, kk]) / dist
        else:
            diff = (data[ii, jj, kk] - base) / dist
        if diff > best:
            best = diff
            bti, btj, btk = si, sj, sk
            bni, bnj, bnk = ii, jj, kk
    return bti, btj, btk, bni, bnj, bnk


@njit(cache=True, inline="always")
def get_best_neighbor_with_shift(
    data: NDArray[np.float64],
    i: np.int64,
    j: np.int64,
    k: np.int64,
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    use_minima: bool = False,
):
    nx, ny, nz = data.shape
    base = data[i, j, k]
    best = 0.0
    bti = btj = btk = 0
    bni = i
    bnj = j
    bnk = k
    bsi = bsj = bsk = 0
    n_trans = neighbor_transforms.shape[0]
    for t in range(n_trans):
        si = neighbor_transforms[t, 0]
        sj = neighbor_transforms[t, 1]
        sk = neighbor_transforms[t, 2]
        dist = neighbor_dists[t]
        ii = i + si
        sii = 0
        while ii < 0:
            ii += nx
            sii -= 1
        while ii >= nx:
            ii -= nx
            sii += 1
        jj = j + sj
        sjj = 0
        while jj < 0:
            jj += ny
            sjj -= 1
        while jj >= ny:
            jj -= ny
            sjj += 1
        kk = k + sk
        skk = 0
        while kk < 0:
            kk += nz
            skk -= 1
        while kk >= nz:
            kk -= nz
            skk += 1
        if use_minima:
            diff = (base - data[ii, jj, kk]) / dist
        else:
            diff = (data[ii, jj, kk] - base) / dist
        if diff > best:
            best = diff
            bti, btj, btk = si, sj, sk
            bni, bnj, bnk = ii, jj, kk
            bsi, bsj, bsk = sii, sjj, skk
    return bti, btj, btk, bni, bnj, bnk, bsi, bsj, bsk


@njit(cache=True, inline="always")
def get_best_non_vac_neighbor_with_shift(
    data: NDArray[np.float64],
    vacuum_mask: NDArray[np.bool_],
    i: np.int64,
    j: np.int64,
    k: np.int64,
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    use_minima: bool = False,
):
    nx, ny, nz = data.shape
    base = data[i, j, k]
    best = 0.0
    bti = btj = btk = 0
    bni = i
    bnj = j
    bnk = k
    bsi = bsj = bsk = 0
    n_trans = neighbor_transforms.shape[0]
    for t in range(n_trans):
        si = neighbor_transforms[t, 0]
        sj = neighbor_transforms[t, 1]
        sk = neighbor_transforms[t, 2]
        dist = neighbor_dists[t]
        ii = i + si
        sii = 0
        while ii < 0:
            ii += nx
            sii -= 1
        while ii >= nx:
            ii -= nx
            sii += 1
        jj = j + sj
        sjj = 0
        while jj < 0:
            jj += ny
            sjj -= 1
        while jj >= ny:
            jj -= ny
            sjj += 1
        kk = k + sk
        skk = 0
        while kk < 0:
            kk += nz
            skk -= 1
        while kk >= nz:
            kk -= nz
            skk += 1
        if vacuum_mask[ii, jj, kk]:
            continue
        if use_minima:
            diff = (base - data[ii, jj, kk]) / dist
        else:
            diff = (data[ii, jj, kk] - base) / dist
        if diff > best:
            best = diff
            bti, btj, btk = si, sj, sk
            bni, bnj, bnk = ii, jj, kk
            bsi, bsj, bsk = sii, sjj, skk
    return bti, btj, btk, bni, bnj, bnk, bsi, bsj, bsk


###############################################################################
# Edge Finding Methods
###############################################################################


@njit(parallel=True, cache=True)
def get_edges(
    labeled_array: NDArray[np.int64],
    neighbor_transforms: NDArray[np.int64],
    vacuum_label: np.int64,
):
    """
    In a 3D array of labeled voxels, finds the voxels that neighbor at
    least one voxel with a different label.

    Parameters
    ----------
    labeled_array : NDArray[np.int64]
        A 3D array where each entry represents the basin label of the point.
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    vacuum_label : NDArray[np.bool_]
        The value representing the vacuum or unassigned points

    Returns
    -------
    edges : NDArray[np.bool_]
        A mask with the same shape as the input grid that is True at points
        on basin edges.

    """
    nx, ny, nz = labeled_array.shape
    # create 3D array to store edges
    edges = np.zeros_like(labeled_array, dtype=np.bool_)
    # loop over each voxel in parallel
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                # if this voxel is part of the vacuum, continue
                # get this voxels label
                label = labeled_array[i, j, k]
                if label == vacuum_label:
                    continue

                # iterate over the neighboring voxels
                for si, sj, sk in neighbor_transforms:
                    # wrap points
                    ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
                    # get neighbors label
                    neigh_label = labeled_array[ii, jj, kk]
                    # if any label is different, the current voxel is an edge.
                    # Note this in our edge array and break
                    # NOTE: we also check that the neighbor is not part of the
                    # vacuum
                    if neigh_label != label and neigh_label != vacuum_label:
                        edges[i, j, k] = True
                        break
    return edges


@njit(parallel=True, cache=True)
def get_edges_w_images(
    labeled_array: NDArray[np.int64],
    images: NDArray[np.int64],
    neighbor_transforms: NDArray[np.int64],
    vacuum_label: np.int64,
):
    """
    In a 3D array of labeled voxels, finds the voxels that neighbor at
    least one voxel with a different label.

    Parameters
    ----------
    labeled_array : NDArray[np.int64]
        A 3D array where each entry represents the basin label of the point.
    images : NDArray[np.int64]
        A 3D array where each entry represents the periodic image of the basin
        the point belongs to
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    vacuum_label : NDArray[np.bool_]
        The value representing the vacuum or unassigned points

    Returns
    -------
    edges : NDArray[np.bool_]
        A mask with the same shape as the input grid that is True at points
        on basin edges.

    """
    nx, ny, nz = labeled_array.shape
    # create 3D array to store edges
    edges = np.zeros_like(labeled_array, dtype=np.bool_)

    max_step = 1
    for t in range(neighbor_transforms.shape[0]):
        ax = abs(neighbor_transforms[t, 0])
        ay = abs(neighbor_transforms[t, 1])
        az = abs(neighbor_transforms[t, 2])
        if ax > max_step:
            max_step = ax
        if ay > max_step:
            max_step = ay
        if az > max_step:
            max_step = az

    for i in prange(nx):
        interior_i = max_step <= i < nx - max_step
        for j in range(ny):
            interior_ij = interior_i and (max_step <= j < ny - max_step)
            for k in range(nz):
                label = labeled_array[i, j, k]
                if label == vacuum_label:
                    continue

                image = images[i, j, k]
                interior = interior_ij and (max_step <= k < nz - max_step)
                for si, sj, sk in neighbor_transforms:
                    if interior:
                        ii = i + si
                        jj = j + sj
                        kk = k + sk
                        ssi = ssj = ssk = 0
                    else:
                        ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
                            i + si, j + sj, k + sk, nx, ny, nz
                        )
                    neigh_label = labeled_array[ii, jj, kk]
                    if neigh_label == vacuum_label:
                        continue
                    if neigh_label != label:
                        edges[i, j, k] = True
                        break

                    neigh_image = images[ii, jj, kk]
                    if neigh_image >= 27:
                        edges[i, j, k] = True
                        break
                    if ssi == 0 and ssj == 0 and ssk == 0:
                        if neigh_image != image:
                            edges[i, j, k] = True
                            break
                    else:
                        si1 = INT_TO_IMAGE[neigh_image, 0] + ssi
                        sj1 = INT_TO_IMAGE[neigh_image, 1] + ssj
                        sk1 = INT_TO_IMAGE[neigh_image, 2] + ssk
                        if (
                            si1 < -1
                            or si1 > 1
                            or sj1 < -1
                            or sj1 > 1
                            or sk1 < -1
                            or sk1 > 1
                            or IMAGE_TO_INT[si1, sj1, sk1] != image
                        ):
                            edges[i, j, k] = True
                            break
    return edges


@njit(parallel=True, cache=True)
def get_edges_w_flat_images(
    labeled_array: NDArray[np.int64],
    images: NDArray[np.int64],
    neighbor_transforms: NDArray[np.int64],
    vacuum_label: np.int64,
):
    """
    In a 3D array of labeled voxels, finds the voxels that neighbor at
    least one voxel with a different label.

    Parameters
    ----------
    labeled_array : NDArray[np.int64]
        A 3D array where each entry represents the basin label of the point.
    images : NDArray[np.int64]
        A 3D array where each entry represents the periodic image of the basin
        the point belongs to
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    vacuum_label : NDArray[np.bool_]
        The value representing the vacuum or unassigned points

    Returns
    -------
    edges : NDArray[np.bool_]
        A mask with the same shape as the input grid that is True at points
        on basin edges.

    """
    nx, ny, nz = labeled_array.shape
    ny_nz = ny * nz
    # create 3D array to store edges
    edges = np.zeros_like(labeled_array, dtype=np.bool_)

    max_step = 1
    for t in range(neighbor_transforms.shape[0]):
        ax = abs(neighbor_transforms[t, 0])
        ay = abs(neighbor_transforms[t, 1])
        az = abs(neighbor_transforms[t, 2])
        if ax > max_step:
            max_step = ax
        if ay > max_step:
            max_step = ay
        if az > max_step:
            max_step = az

    for i in prange(nx):
        interior_i = max_step <= i < nx - max_step
        for j in range(ny):
            interior_ij = interior_i and (max_step <= j < ny - max_step)
            for k in range(nz):
                label = labeled_array[i, j, k]
                if label == vacuum_label:
                    continue

                flat_idx = coords_to_flat(i, j, k, ny_nz, nz)
                mi = images[flat_idx, 0]
                mj = images[flat_idx, 1]
                mk = images[flat_idx, 2]
                interior = interior_ij and (max_step <= k < nz - max_step)
                for si, sj, sk in neighbor_transforms:
                    if interior:
                        ii = i + si
                        jj = j + sj
                        kk = k + sk
                        ssi = ssj = ssk = 0
                    else:
                        ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
                            i + si, j + sj, k + sk, nx, ny, nz
                        )
                    neigh_label = labeled_array[ii, jj, kk]
                    if neigh_label == vacuum_label:
                        continue
                    if neigh_label != label:
                        edges[i, j, k] = True
                        break

                    flat_neigh = coords_to_flat(ii, jj, kk, ny_nz, nz)
                    if (
                        images[flat_neigh, 0] + ssi != mi
                        or images[flat_neigh, 1] + ssj != mj
                        or images[flat_neigh, 2] + ssk != mk
                    ):
                        edges[i, j, k] = True
                        break
    return edges


@njit(inline="always", cache=True)
def get_differing_neighs(
    i,
    j,
    k,
    nx,
    ny,
    nz,
    labels,
    images,
    neighbor_transforms,
    vacuum_label,
):
    # get the label at this point
    label0 = labels[i, j, k]
    if label0 == vacuum_label:
        return 0
    image0 = images[i, j, k]

    # initialize potential alternative labels
    label1 = -1
    image1 = -1
    unique = 0

    # iterate over transforms
    for trans in range(neighbor_transforms.shape[0]):
        # if we've found more than two neighbors, immediately break
        if unique == 2:
            break

        # get shifts
        si = neighbor_transforms[trans, 0]
        sj = neighbor_transforms[trans, 1]
        sk = neighbor_transforms[trans, 2]

        # wrap around periodic edges and store shift
        ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
            i + si, j + sj, k + sk, nx, ny, nz
        )

        # skip points in the vacuum
        neigh_label = labels[ii, jj, kk]
        if neigh_label == vacuum_label:
            continue

        # get the label and image of this neighbor
        neigh_image = images[ii, jj, kk]
        if neigh_image >= 27:
            is_diff = True
        elif ssi == 0 and ssj == 0 and ssk == 0:
            is_diff = neigh_label != label0 or neigh_image != image0
        else:
            si1 = INT_TO_IMAGE[neigh_image, 0] + ssi
            sj1 = INT_TO_IMAGE[neigh_image, 1] + ssj
            sk1 = INT_TO_IMAGE[neigh_image, 2] + ssk
            if si1 < -1 or si1 > 1 or sj1 < -1 or sj1 > 1 or sk1 < -1 or sk1 > 1:
                is_diff = True
            else:
                neigh_image = IMAGE_TO_INT[si1, sj1, sk1]
                is_diff = neigh_label != label0 or neigh_image != image0

        # compare to any previous labels and update our unique number
        if unique == 0:
            if is_diff:
                label1 = neigh_label
                image1 = neigh_image
                unique = 1
        elif unique == 1:
            if is_diff and (neigh_label != label1 or neigh_image != image1):
                unique = 2

    return unique


@njit(inline="always", cache=True)
def get_differing_neighs_thin(
    i,
    j,
    k,
    nx,
    ny,
    nz,
    data,
    labels,
    images,
    neighbor_transforms,
    vacuum_label,
    use_minima,
):

    label0 = labels[i, j, k]
    if label0 == vacuum_label:
        return 0

    image0 = images[i, j, k]
    value0 = data[i, j, k]

    label1 = -1
    image1 = -1
    unique = 0

    for si, sj, sk in neighbor_transforms:

        ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
            i + si, j + sj, k + sk, nx, ny, nz
        )

        neigh_label = labels[ii, jj, kk]
        if neigh_label == vacuum_label:
            continue

        val = data[ii, jj, kk]

        if use_minima:
            if val > value0:
                continue
        else:
            if val < value0:
                continue

        neigh_image = images[ii, jj, kk]
        if neigh_image >= 27:
            diff0 = True
        elif ssi == 0 and ssj == 0 and ssk == 0:
            diff0 = (neigh_label != label0) or (neigh_image != image0)
        else:
            si1 = INT_TO_IMAGE[neigh_image, 0] + ssi
            sj1 = INT_TO_IMAGE[neigh_image, 1] + ssj
            sk1 = INT_TO_IMAGE[neigh_image, 2] + ssk
            if si1 < -1 or si1 > 1 or sj1 < -1 or sj1 > 1 or sk1 < -1 or sk1 > 1:
                diff0 = True
            else:
                neigh_image = IMAGE_TO_INT[si1, sj1, sk1]
                diff0 = (neigh_label != label0) or (neigh_image != image0)

        if unique == 0:
            if diff0:
                label1 = neigh_label
                image1 = neigh_image
                unique = 1

        else:
            if diff0 and ((neigh_label != label1) or (neigh_image != image1)):
                return 2

    return unique


@njit(parallel=True, cache=True)
def get_thin_basin_edges(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    images: NDArray[np.int64],
    neighbor_transforms: NDArray[np.int64],
    use_minima: bool,
    vacuum_label: NDArray[np.bool_],
):
    nx, ny, nz = labels.shape
    # create 3D array to store edges
    edges = np.zeros_like(labels, dtype=np.uint8)

    # loop over each voxel in parallel
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                # check if this point has 0, 1, or 2 neighbors with different
                # labels
                num_neighs = get_differing_neighs_thin(
                    i,
                    j,
                    k,
                    nx,
                    ny,
                    nz,
                    data,
                    labels,
                    images,
                    neighbor_transforms,
                    vacuum_label,
                    use_minima,
                )

                if num_neighs == 0:
                    # not an edge
                    continue
                elif num_neighs == 1:
                    # meeting of two basins
                    edges[i, j, k] = 1
                else:
                    # meeting of multiple basins
                    edges[i, j, k] = 2

    return edges


###############################################################################
# Morse Manifold Methods
###############################################################################


@njit(parallel=True, cache=True)
def get_manifold_labels(
    maxima_labels: NDArray[np.int64],
    minima_labels: NDArray[np.int64],
    maxima_images: NDArray[np.int64],
    minima_images: NDArray[np.int64],
    maxima_groups: list[NDArray],
    minima_groups: list[NDArray],
    neighbor_transforms: NDArray[np.int64],
    maxima_vacuum_label: int,
    minima_vacuum_label: int,
):
    """
    Takes the 3-manifolds of maxima and minima and determines the rough locations
    of the following manifolds:

        0: minima
        1: 1-saddle
        2: 2-saddle
        3: maxima
        4: meeting of 2 minima basins (saddle-1 unstable manifold)
        5: meeting of 2 maxima basins (saddle-2 stable manifold)
        6: meeting of 2 minima basins and 2 maxima basins (1D connections between critical points)
        7: meeting of at least 3 minima basin borders (saddle-2 unstable manifold)
        8: meeting of at least 3 maxima basin borders (saddle-1 stable manifold)

        255: overlapping maxima/minima basin
    """
    nx, ny, nz = maxima_labels.shape
    # create 3D array to store edges
    edges = np.full_like(maxima_labels, np.iinfo(np.uint8).max, dtype=np.uint8)

    # add maxima/minima
    for group in minima_groups:
        for i, j, k in group:
            edges[i, j, k] = 0

    for group in maxima_groups:
        for i, j, k in group:
            edges[i, j, k] = 3

    # loop over each voxel in parallel
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):

                # if this voxel is part of a minimum or maximum, continue
                if edges[i, j, k] == 0 or edges[i, j, k] == 3:
                    continue

                # check if this point has 0, 1, or 2 neighbors with different
                # labels
                num_neighs = get_differing_neighs(
                    i,
                    j,
                    k,
                    nx,
                    ny,
                    nz,
                    maxima_labels,
                    maxima_images,
                    neighbor_transforms,
                    maxima_vacuum_label,
                )
                opp_num_neighs = get_differing_neighs(
                    i,
                    j,
                    k,
                    nx,
                    ny,
                    nz,
                    minima_labels,
                    minima_images,
                    neighbor_transforms,
                    minima_vacuum_label + 1,  # include vacuum edges
                )

                if num_neighs == 1 and opp_num_neighs > 1:
                    # saddle 2
                    edges[i, j, k] = 2
                elif num_neighs > 1 and opp_num_neighs == 1:
                    # saddle 1
                    edges[i, j, k] = 1
                elif num_neighs < 1 and opp_num_neighs == 1:
                    # edge of minima manifold
                    edges[i, j, k] = 4
                elif num_neighs == 1 and opp_num_neighs < 1:
                    # edge of maxima manifold
                    edges[i, j, k] = 5
                elif num_neighs == 1 and opp_num_neighs == 1:
                    # edge of both maxima/minima manifold
                    edges[i, j, k] = 6
                elif num_neighs < 1 and opp_num_neighs > 1:
                    # meeting of at least three minima manifolds
                    edges[i, j, k] = 7
                elif num_neighs > 1 and opp_num_neighs < 1:
                    # meeting of at least three maxima manifolds
                    edges[i, j, k] = 8

    return edges


###############################################################################
# Property Calculating Methods
###############################################################################


@njit(cache=True)
def get_neighboring_basin_surface_area(
    labeled_array: NDArray[np.int64],
    neighbor_transforms: NDArray[np.int64],
    neighbor_areas: NDArray[np.float64],
    label_num: int,
):
    """
    In a 3D array of labeled voxels, approximately calculates the surface area
    of contact between each basin using the voxel voronoi surface.

    Parameters
    ----------
    labeled_array : NDArray[np.int64]
        A 3D array where each entry represents the basin label of the point.
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    neighbor_areas : NDArray[np.int64]
        The surface area of each neighbor at the corresponding transform.
    label_num : int,
        The total number of labels

    Returns
    -------
    connection_counts : NDArray[np.bool_]
        A 2D array with indices i, j where i is the label index, j is the neighboring
        label index, and the entry at i, j is the total area in contact between
        these labels. One extra index is added that stores the number of connections
        to the vacuum for each atom.

    """
    nx, ny, nz = labeled_array.shape
    # create a 2D array to store total number of connections
    connection_counts = np.zeros((label_num, label_num + 1), dtype=np.float64)

    # loop over each voxel. We can't do this in parallel as we may write to the
    # same entry and cause a race condition.
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # if this voxel is part of the vacuum, continue
                label = labeled_array[i, j, k]
                if label == label_num:
                    continue

                # iterate over the neighboring voxels
                for (si, sj, sk), area in zip(neighbor_transforms, neighbor_areas):
                    # wrap points
                    ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
                    # get neighbors label
                    neigh_label = labeled_array[ii, jj, kk]
                    # if this is the same label, skip it
                    if label == neigh_label:
                        continue
                    # add to our count for this connection
                    connection_counts[label, neigh_label] += area
    return connection_counts


@njit(parallel=True, cache=True)
def get_basin_charges_and_volumes(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    cell_volume: np.float64,
    extrema_num: np.int64,
):
    nx, ny, nz = data.shape
    total_points = nx * ny * nz
    local_charges = np.zeros((nx, extrema_num), dtype=np.float64)
    local_volumes = np.zeros((nx, extrema_num), dtype=np.float64)
    local_vac_charge = np.zeros(nx, dtype=np.float64)
    local_vac_volume = np.zeros(nx, dtype=np.float64)
    vacuum_val = extrema_num
    for i in prange(nx):
        vc = 0.0
        vv = 0.0
        for j in range(ny):
            for k in range(nz):
                charge = data[i, j, k]
                label = labels[i, j, k]
                if label == vacuum_val:
                    vc += charge
                    vv += 1.0
                else:
                    local_charges[i, label] += charge
                    local_volumes[i, label] += 1.0
        local_vac_charge[i] = vc
        local_vac_volume[i] = vv

    charges = np.zeros(extrema_num, dtype=np.float64)
    volumes = np.zeros(extrema_num, dtype=np.float64)
    vacuum_charge = 0.0
    vacuum_volume = 0.0
    for i in range(nx):
        vacuum_charge += local_vac_charge[i]
        vacuum_volume += local_vac_volume[i]
        for b in range(extrema_num):
            charges[b] += local_charges[i, b]
            volumes[b] += local_volumes[i, b]

    inv_total = 1.0 / total_points
    vol_scale = cell_volume * inv_total
    volumes *= vol_scale
    charges *= inv_total
    vacuum_volume *= vol_scale
    vacuum_charge *= inv_total
    return charges, volumes, vacuum_charge, vacuum_volume


@njit(parallel=True, cache=True)
def get_min_avg_surface_dists(
    labels,
    frac_coords,
    edge_mask,
    matrix,
    max_value,
):
    nx, ny, nz = labels.shape
    n_labels = len(frac_coords)
    local_dists = np.full((nx, n_labels), max_value, dtype=np.float64)
    local_sums = np.zeros((nx, n_labels), dtype=np.float64)
    local_counts = np.zeros((nx, n_labels), dtype=np.float64)
    inv_nx = 1.0 / nx
    inv_ny = 1.0 / ny
    inv_nz = 1.0 / nz
    m00, m01, m02 = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    m10, m11, m12 = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    m20, m21, m22 = matrix[2, 0], matrix[2, 1], matrix[2, 2]
    for i in prange(nx):
        fi = i * inv_nx
        for j in range(ny):
            fj = j * inv_ny
            for k in range(nz):
                if not edge_mask[i, j, k]:
                    continue
                label = labels[i, j, k]
                local_counts[i, label] += 1.0
                fk = k * inv_nz
                di = frac_coords[label, 0] - fi
                dj = frac_coords[label, 1] - fj
                dk = frac_coords[label, 2] - fk
                di -= round(di)
                dj -= round(dj)
                dk -= round(dk)
                ci = di * m00 + dj * m10 + dk * m20
                cj = di * m01 + dj * m11 + dk * m21
                ck = di * m02 + dj * m12 + dk * m22
                dist = (ci * ci + cj * cj + ck * ck) ** 0.5
                local_sums[i, label] += dist
                if dist < local_dists[i, label]:
                    local_dists[i, label] = dist

    dists = np.full(n_labels, max_value, dtype=np.float64)
    dist_sums = np.zeros(n_labels, dtype=np.float64)
    edge_totals = np.zeros(n_labels, dtype=np.float64)
    for i in range(nx):
        for b in range(n_labels):
            if local_dists[i, b] < dists[b]:
                dists[b] = local_dists[i, b]
            dist_sums[b] += local_sums[i, b]
            edge_totals[b] += local_counts[i, b]
    average_dists = dist_sums / edge_totals
    return dists, average_dists


#############################################################################
# Other Helper Functions
#############################################################################


@njit(parallel=True, cache=True)
def get_extrema(
    data: NDArray[np.float64],
    neighbor_transforms: NDArray[np.int64],
    vacuum_mask: NDArray[np.bool_],
    use_minima: bool = False,
):
    """
    For a 3D array of data, return a mask that is True at local extrema.

    Parameters
    ----------
    data : NDArray[np.float64]
        A 3D array of data.
    neighbor_transforms : NDArray[np.int64]
        The transformations from each voxel to its neighbors.
    vacuum_mask : NDArray[np.bool_]
        A 3D array representing the location of the vacuum
    use_minima : bool, optional
        Whether or not to search for minima instead of extrema.

    Returns
    -------
    extrema : NDArray[np.bool_]
        A mask with the same shape as the input grid that is True at points
        that are local extrema.

    """
    nx, ny, nz = data.shape
    # create 3D array to store extrema
    extrema = np.zeros_like(data, dtype=np.bool_)
    factor = -1 if use_minima else 1

    for i in prange(nx):
        interior_i = 1 <= i < nx - 1
        for j in range(ny):
            interior_ij = interior_i and (1 <= j < ny - 1)
            for k in range(nz):
                if vacuum_mask[i, j, k]:
                    continue
                value = data[i, j, k] * factor
                is_max = True
                interior = interior_ij and (1 <= k < nz - 1)
                for si, sj, sk in neighbor_transforms:
                    if interior:
                        ii = i + si
                        jj = j + sj
                        kk = k + sk
                    else:
                        ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
                    if data[ii, jj, kk] * factor > value:
                        is_max = False
                        break

                if is_max:
                    extrema[i, j, k] = True
    return extrema


@njit(parallel=True, cache=True)
def pointer_jump_step(pointers, next_pointers, images, next_images):
    n = pointers.size
    changed = 0
    for idx in prange(n):
        p = pointers[idx]
        gp = pointers[p]
        if p == gp:
            next_pointers[idx] = p
            next_images[idx, 0] = images[idx, 0]
            next_images[idx, 1] = images[idx, 1]
            next_images[idx, 2] = images[idx, 2]
        else:
            next_pointers[idx] = gp
            next_images[idx, 0] = images[idx, 0] + images[p, 0]
            next_images[idx, 1] = images[idx, 1] + images[p, 1]
            next_images[idx, 2] = images[idx, 2] + images[p, 2]
            changed += 1
    return changed > 0


@njit(cache=True)
def collect_unique_roots(pointers, has_vacuum, max_val):
    n = pointers.size
    count = 0
    for idx in range(n):
        if pointers[idx] == idx:
            count += 1
    total = count + (1 if has_vacuum else 0)
    roots = np.empty(total, dtype=pointers.dtype)
    pos = 0
    for idx in range(n):
        if pointers[idx] == idx:
            roots[pos] = idx
            pos += 1
    if has_vacuum:
        roots[pos] = max_val
    return roots


@njit(parallel=True, cache=True)
def remap_roots(pointers, unique_roots, out):
    n = pointers.size
    n_roots = unique_roots.size
    for idx in prange(n):
        val = pointers[idx]
        # Binary search on small sorted unique_roots array
        lo = 0
        hi = n_roots - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            rv = unique_roots[mid]
            if rv < val:
                lo = mid + 1
            elif rv > val:
                hi = mid - 1
            else:
                out[idx] = mid
                break


@njit(parallel=True, cache=True)
def condense_images_numba(images):
    n = images.shape[0]
    out = np.empty(n, dtype=np.uint8)
    for idx in prange(n):
        c0 = images[idx, 0]
        c1 = images[idx, 1]
        c2 = images[idx, 2]
        if c0 < -1:
            c0 = -1
        elif c0 > 1:
            c0 = 1
        if c1 < -1:
            c1 = -1
        elif c1 > 1:
            c1 = 1
        if c2 < -1:
            c2 = -1
        elif c2 > 1:
            c2 = 1
        out[idx] = (c0 + 1) * 9 + (c1 + 1) * 3 + (c2 + 1)
    return out


@njit(parallel=True, cache=True)
def finalize_neargrid_labels(labels, out):
    nx, ny, nz = labels.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                val = labels[i, j, k]
                out[i, j, k] = (val if val >= 0 else -val) - 1


@njit(parallel=True, cache=True)
def assign_basins_to_atoms_numba(basin_frac, atom_frac, matrix, max_dist):
    n_basins = basin_frac.shape[0]
    n_atoms = atom_frac.shape[0]
    assigned = np.empty(n_basins, dtype=np.int64)
    best_dists = np.empty(n_basins, dtype=np.float64)
    m00, m01, m02 = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    m10, m11, m12 = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    m20, m21, m22 = matrix[2, 0], matrix[2, 1], matrix[2, 2]
    for bi in prange(n_basins):
        bf0 = basin_frac[bi, 0]
        bf1 = basin_frac[bi, 1]
        bf2 = basin_frac[bi, 2]
        best_d2 = max_dist * max_dist + 1.0
        best_a = -1
        for ai in range(n_atoms):
            df0 = atom_frac[ai, 0] - bf0
            df1 = atom_frac[ai, 1] - bf1
            df2 = atom_frac[ai, 2] - bf2
            df0 -= np.floor(df0 + 0.5)
            df1 -= np.floor(df1 + 0.5)
            df2 -= np.floor(df2 + 0.5)
            cx = df0 * m00 + df1 * m10 + df2 * m20
            cy = df0 * m01 + df1 * m11 + df2 * m21
            cz = df0 * m02 + df1 * m12 + df2 * m22
            d2 = cx * cx + cy * cy + cz * cz
            if d2 < best_d2:
                best_d2 = d2
                best_a = ai
        assigned[bi] = best_a
        best_dists[bi] = best_d2**0.5
    return assigned, best_dists


@njit(parallel=True, cache=True)
def update_labels_and_images(
    labels,
    images,
    label_map,
    image_map,
    new_vacuum_label,
):
    nx, ny, nz = labels.shape
    vacuum_label = len(label_map)

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                label = labels[i, j, k]
                if label == vacuum_label:
                    labels[i, j, k] = new_vacuum_label
                    continue
                img = images[i, j, k]
                maxima_shift = image_map[label]
                if img >= 27:
                    img = 13
                if maxima_shift >= 27:
                    maxima_shift = 13
                si = INT_TO_IMAGE[img, 0] + INT_TO_IMAGE[maxima_shift, 0]
                sj = INT_TO_IMAGE[img, 1] + INT_TO_IMAGE[maxima_shift, 1]
                sk = INT_TO_IMAGE[img, 2] + INT_TO_IMAGE[maxima_shift, 2]
                if si < -1:
                    si = -1
                elif si > 1:
                    si = 1
                if sj < -1:
                    sj = -1
                elif sj > 1:
                    sj = 1
                if sk < -1:
                    sk = -1
                elif sk > 1:
                    sk = 1
                images[i, j, k] = IMAGE_TO_INT[si, sj, sk]
                labels[i, j, k] = label_map[label]

    return labels, images
