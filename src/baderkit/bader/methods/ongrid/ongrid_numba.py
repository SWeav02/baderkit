# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import coords_to_flat
from baderkit.global_numba.basins import get_best_neighbor_with_shift


@njit(parallel=True, cache=True)
def get_steepest_pointers(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    images: NDArray[np.int8],
    neighbor_transforms: NDArray[np.int64],
    neighbor_dists: NDArray[np.float64],
    vacuum_mask: NDArray[np.bool_],
    extrema_mask: NDArray[np.bool_],
    use_minima: bool = False,
):
    """
    For each voxel in a 3D grid of data, finds the index of the neighboring voxel with
    the highest value, weighted by distance.
    """
    nx, ny, nz = data.shape
    ny_nz = ny * nz
    for i in prange(nx):
        i_off = i * ny_nz
        for j in range(ny):
            ij_off = i_off + j * nz
            for k in range(nz):
                if vacuum_mask[i, j, k] or extrema_mask[i, j, k]:
                    continue
                _, _, _, x, y, z, si, sj, sk = get_best_neighbor_with_shift(
                    data=data,
                    i=i,
                    j=j,
                    k=k,
                    neighbor_transforms=neighbor_transforms,
                    neighbor_dists=neighbor_dists,
                    use_minima=use_minima,
                )
                flat_idx = ij_off + k
                labels[flat_idx] = coords_to_flat(x, y, z, ny_nz, nz)
                images[flat_idx, 0] = si
                images[flat_idx, 1] = sj
                images[flat_idx, 2] = sk

    return labels, images
