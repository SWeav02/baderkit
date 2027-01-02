# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import coords_to_flat, flat_to_coords, wrap_point


@njit(parallel=True, cache=True)
def get_interior_basin_charges_and_volumes(
    data: NDArray[np.float64],
    labels: NDArray[np.int64],
    extrema_num: np.int64,
    edge_mask: NDArray[np.bool_],
):
    nx, ny, nz = data.shape
    local_charges = np.zeros((nx, extrema_num), dtype=np.float64)
    local_volumes = np.zeros((nx, extrema_num), dtype=np.float64)
    local_vac_charge = np.zeros(nx, dtype=np.float64)
    local_vac_volume = np.zeros(nx, dtype=np.float64)

    for i in prange(nx):
        vc = 0.0
        vv = 0.0
        for j in range(ny):
            for k in range(nz):
                if edge_mask[i, j, k]:
                    continue
                charge = data[i, j, k]
                label = labels[i, j, k]
                if label == extrema_num:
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

    return charges, volumes, vacuum_charge, vacuum_volume


@njit(parallel=True, cache=True)
def get_edge_charges_volumes(
    reference_data,
    charge_data,
    edge_indices,
    sorted_indices,
    labels,
    charges,
    volumes,
    vacuum_label,
    neighbor_transforms,
    neighbor_alpha,
    use_minima: bool = False,
):
    nx, ny, nz = reference_data.shape
    ny_nz = ny * nz
    num_coords = len(sorted_indices)
    full_num_coords = nx * ny * nz

    n_trans = len(neighbor_transforms)
    flux_array = np.empty((num_coords, n_trans), dtype=np.float64)
    neigh_array = np.empty((num_coords, n_trans), dtype=np.int64)
    neigh_nums = np.empty(num_coords, dtype=np.uint8)

    # Compact edge-only charge/volume arrays + 4-byte index map instead of two
    # full-grid float64 arrays.
    idx_to_edge = np.full(full_num_coords, -1, dtype=np.int32)
    edge_charge = np.empty(num_coords, dtype=np.float64)
    edge_volume = np.ones(num_coords, dtype=np.float64)

    for sorted_idx in prange(num_coords):
        edge_idx = sorted_indices[sorted_idx]
        i = edge_indices[edge_idx, 0]
        j = edge_indices[edge_idx, 1]
        k = edge_indices[edge_idx, 2]
        voxel_idx = coords_to_flat(i, j, k, ny_nz, nz)
        idx_to_edge[voxel_idx] = sorted_idx
        base_value = reference_data[i, j, k]
        edge_charge[sorted_idx] = charge_data[i, j, k]
        total_flux = 0.0
        neigh_num = 0
        for t in range(n_trans):
            si = neighbor_transforms[t, 0]
            sj = neighbor_transforms[t, 1]
            sk = neighbor_transforms[t, 2]
            alpha = neighbor_alpha[t]
            ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
            label = labels[ii, jj, kk]
            if label == vacuum_label:
                continue
            neigh_value = reference_data[ii, jj, kk]
            if (
                not use_minima
                and neigh_value <= base_value
                or use_minima
                and neigh_value >= base_value
            ):
                continue
            neigh_idx = coords_to_flat(ii, jj, kk, ny_nz, nz)
            flux = abs(neigh_value - base_value) * alpha
            flux_array[sorted_idx, neigh_num] = flux
            total_flux += flux
            neigh_array[sorted_idx, neigh_num] = neigh_idx
            neigh_num += 1

        if total_flux == 0.0:
            neigh_nums[sorted_idx] = 0
            continue

        neigh_nums[sorted_idx] = neigh_num
        inv_flux = 1.0 / total_flux
        for m in range(neigh_num):
            flux_array[sorted_idx, m] *= inv_flux

    for sorted_idx in range(num_coords):
        neigh_num = neigh_nums[sorted_idx]
        charge = edge_charge[sorted_idx]
        volume = edge_volume[sorted_idx]

        if neigh_num == 0:
            edge_idx = sorted_indices[sorted_idx]
            i = edge_indices[edge_idx, 0]
            j = edge_indices[edge_idx, 1]
            k = edge_indices[edge_idx, 2]
            label = labels[i, j, k]
            charges[label] += charge
            volumes[label] += volume
            continue

        for neigh_idx in range(neigh_num):
            neigh = neigh_array[sorted_idx, neigh_idx]
            flux = flux_array[sorted_idx, neigh_idx]
            ne = idx_to_edge[neigh]
            if ne < 0:
                ni, nj, nk = flat_to_coords(neigh, ny_nz, nz)
                neigh_label = labels[ni, nj, nk]
                charges[neigh_label] += charge * flux
                volumes[neigh_label] += volume * flux
            else:
                edge_charge[ne] += charge * flux
                edge_volume[ne] += volume * flux

    return charges, volumes
