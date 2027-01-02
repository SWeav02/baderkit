# -*- coding: utf-8 -*-
import math

import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always")
def matrix_numba(matrix, i, j, k):
    ci = i * matrix[0, 0] + j * matrix[1, 0] + k * matrix[2, 0]
    cj = i * matrix[0, 1] + j * matrix[1, 1] + k * matrix[2, 1]
    ck = i * matrix[0, 2] + j * matrix[1, 2] + k * matrix[2, 2]
    return ci, cj, ck


@njit(cache=True)
def is_along_bond(
    feature_frac_coord,
    atom_frac_coords,
    atom_cart_coords,
    matrix,
    min_bond_angle,
):
    first_dist_sq = 1e12
    second_dist_sq = 1e12
    third_dist_sq = 1e12

    fvx = fvy = fvz = 0.0
    svx = svy = svz = 0.0
    first_atom = -1
    second_atom = -1

    n_atoms = len(atom_cart_coords)
    fi, fj, fk = feature_frac_coord
    for si in (-1, 0, 1):
        ti = fi + si
        for sj in (-1, 0, 1):
            tj = fj + sj
            for sk in (-1, 0, 1):
                tk = fk + sk
                ci, cj, ck = matrix_numba(matrix, ti, tj, tk)
                for i in range(n_atoms):
                    di = atom_cart_coords[i, 0] - ci
                    dj = atom_cart_coords[i, 1] - cj
                    dk = atom_cart_coords[i, 2] - ck
                    dist_sq = di * di + dj * dj + dk * dk
                    if dist_sq <= first_dist_sq:
                        third_dist_sq = second_dist_sq
                        second_dist_sq = first_dist_sq
                        svx, svy, svz = fvx, fvy, fvz
                        second_atom = first_atom
                        first_dist_sq = dist_sq
                        fvx, fvy, fvz = di, dj, dk
                        first_atom = i
                    elif dist_sq <= second_dist_sq:
                        third_dist_sq = second_dist_sq
                        second_dist_sq = dist_sq
                        svx, svy, svz = di, dj, dk
                        second_atom = i
                    elif dist_sq < third_dist_sq:
                        third_dist_sq = dist_sq

    first_dist = math.sqrt(first_dist_sq)
    second_dist = math.sqrt(second_dist_sq)
    third_dist = math.sqrt(third_dist_sq)

    # check if third neighbor is within 1% of second
    if (third_dist - second_dist) / second_dist < 0.01:
        return False, first_atom, second_atom

    dot = fvx * svx + fvy * svy + fvz * svz
    cos_theta = dot / (first_dist * second_dist)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    theta = math.acos(cos_theta)

    if theta < min_bond_angle:
        return False, first_atom, second_atom
    return True, first_atom, second_atom


@njit(parallel=True, cache=True)
def is_along_bond_all(
    feature_frac_coords,
    atom_frac_coords,
    atom_cart_coords,
    matrix,
    min_bond_angle,
):
    n_features = len(feature_frac_coords)
    features_along_bond = np.zeros(n_features, dtype=np.bool_)
    atom_neighs = np.empty((n_features, 2), dtype=np.uint16)
    for i in prange(n_features):
        in_tolerance, atom0, atom1 = is_along_bond(
            feature_frac_coords[i],
            atom_frac_coords,
            atom_cart_coords,
            matrix,
            min_bond_angle,
        )
        features_along_bond[i] = in_tolerance
        atom_neighs[i, 0] = atom0
        atom_neighs[i, 1] = atom1
    return features_along_bond, atom_neighs
