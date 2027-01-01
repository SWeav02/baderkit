# -*- coding: utf-8 -*-

import math

import numpy as np
from numba import njit, prange

from baderkit.global_numba.transforms import INT_TO_IMAGE


@njit(cache=True, parallel=True)
def get_core_dist_ratios(
    labels,
    basin_frac_coords,
    atom_frac_coords,
    matrix,
    nna_indices,
    core_basins,
    volume_bond_fracs,
):
    nx, ny, nz = labels.shape
    n_atoms = len(atom_frac_coords)
    basin_fracs = np.zeros(len(basin_frac_coords), dtype=np.float64)

    for nna_idx in prange(len(nna_indices)):
        local_idx = nna_indices[nna_idx]
        lx = basin_frac_coords[local_idx, 0]
        ly = basin_frac_coords[local_idx, 1]
        lz = basin_frac_coords[local_idx, 2]
        local_bond_frac = volume_bond_fracs[local_idx]
        total_basin_frac = 0.0
        total_frac = 0.0

        for r in range(local_bond_frac.shape[0]):
            atom_idx = int(local_bond_frac[r, 0])
            if atom_idx >= n_atoms:
                continue
            atom_image = int(local_bond_frac[r, 1])
            frac = local_bond_frac[r, 2]
            ax = atom_frac_coords[atom_idx, 0] + INT_TO_IMAGE[atom_image, 0]
            ay = atom_frac_coords[atom_idx, 1] + INT_TO_IMAGE[atom_image, 1]
            az = atom_frac_coords[atom_idx, 2] + INT_TO_IMAGE[atom_image, 2]

            dx = lx - ax
            dy = ly - ay
            dz = lz - az
            # Match linear_slice default n=100 points: t = s / 99
            n_pts = 100
            inv_nm1 = 1.0 / (n_pts - 1)
            first_non_core = n_pts - 1
            for s in range(n_pts):
                t = s * inv_nm1
                fi = (ax + t * dx) * nx
                fj = (ay + t * dy) * ny
                fk = (az + t * dz) * nz
                ii = int(round(fi)) % nx
                jj = int(round(fj)) % ny
                kk = int(round(fk)) % nz
                lbl = int(labels[ii, jj, kk])
                if core_basins[lbl] == -1:
                    first_non_core = s
                    break

            if first_non_core == 0:
                continue
            total_frac += frac
            atom_frac = first_non_core * inv_nm1
            nna_frac = 1.0 - atom_frac
            total_basin_frac += nna_frac * frac

        if total_frac == 0.0:
            continue
        basin_fracs[local_idx] = total_basin_frac / total_frac

    return basin_fracs


@njit(cache=True, parallel=True)
def get_core_dists(
    basin_frac_coords,
    atom_frac_coords,
    matrix,
    volume_bond_fracs,
):
    n_atoms = len(atom_frac_coords)
    n_basins = len(basin_frac_coords)
    basin_dists = np.zeros(n_basins, dtype=np.float64)
    m00, m01, m02 = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    m10, m11, m12 = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    m20, m21, m22 = matrix[2, 0], matrix[2, 1], matrix[2, 2]

    for local_idx in prange(n_basins):
        lx = basin_frac_coords[local_idx, 0]
        ly = basin_frac_coords[local_idx, 1]
        lz = basin_frac_coords[local_idx, 2]
        local_bond_frac = volume_bond_fracs[local_idx]
        weighted_dist = 0.0
        total_frac = 0.0

        for r in range(local_bond_frac.shape[0]):
            atom_idx = int(local_bond_frac[r, 0])
            if atom_idx >= n_atoms:
                continue
            atom_image = int(local_bond_frac[r, 1])
            frac = local_bond_frac[r, 2]
            dx = atom_frac_coords[atom_idx, 0] + INT_TO_IMAGE[atom_image, 0] - lx
            dy = atom_frac_coords[atom_idx, 1] + INT_TO_IMAGE[atom_image, 1] - ly
            dz = atom_frac_coords[atom_idx, 2] + INT_TO_IMAGE[atom_image, 2] - lz
            cx = dx * m00 + dy * m10 + dz * m20
            cy = dx * m01 + dy * m11 + dz * m21
            cz = dx * m02 + dy * m12 + dz * m22
            total_frac += frac
            weighted_dist += math.sqrt(cx * cx + cy * cy + cz * cz) * frac

        if total_frac == 0.0:
            continue
        basin_dists[local_idx] = weighted_dist / total_frac

    return basin_dists
