# -*- coding: utf-8 -*-

import math

import numpy as np
from numba import njit, prange

from baderkit.global_numba.interpolation import interp_nearest, interp_spline


@njit(cache=True)
def get_elf_radius(
    data,
    local_labels,
    atom_idx,
    atom_coords,
    neigh_coords,
    all_frac_coords,
    label_map,
    bond_dist,
    line_res: int = 20,
):
    """
    Calculates the fraction along a bond between two atoms that corresponds
    to the bond radius. Uses ELF data and an array representing
    which atom/nna a grid point belongs to using zero-flux data

    Parameters
    ----------
    data : NDArray
        The ELF data.
    local_labels : NDArray
        The labeled grid for elf basins.
    atom_idx : int
        The index of the first atom in the bond.
    atom_coords : NDArray
        The fractional coordinates of the first atom in the bond.
    neigh_coords : NDArray
        The fractional coordinates of the second atom in the bond.
    all_frac_coords : NDArray
        The fractional coordinates of all atoms/dummy atoms in the structure
    label_map : NDArray
        The atomic indices that each value in the local_labels array maps onto.
    bond_dist : float
        The lenght of the bond.
    line_res : int, optional
        The number of points per angstrom to interpolate. The default is 20.

    Returns
    -------
    tuple
        The radius, whether or not the bond is covalent, and whether or not no
        radius was able to be found.

    """
    num_atoms = len(all_frac_coords)
    possible_vals = num_atoms + 4

    # get the number of points to interpolate
    num_points = int(round(bond_dist * line_res))
    # I want this to always be odd because it is common for the exact midpoint
    # to be the correct fraction. This isn't required, but results in clean
    # values in these cases
    if num_points % 2 == 0:
        num_points += 1

    # get the vector pointing from each point along the line to the next
    inv_nm1 = 1.0 / (num_points - 1)
    sx = (neigh_coords[0] - atom_coords[0]) * inv_nm1
    sy = (neigh_coords[1] - atom_coords[1]) * inv_nm1
    sz = (neigh_coords[2] - atom_coords[2]) * inv_nm1
    ax = atom_coords[0]
    ay = atom_coords[1]
    az = atom_coords[2]

    values = np.empty(num_points, dtype=np.float64)
    labels = np.empty(num_points, dtype=np.int64)
    for point_idx in range(num_points):
        x = ax + float(point_idx) * sx
        y = ay + float(point_idx) * sy
        z = az + float(point_idx) * sz
        values[point_idx] = interp_spline(x, y, z, data)
        label = int(interp_nearest(x, y, z, local_labels))
        label = label_map[label]
        if label >= num_atoms:
            labels[point_idx] = label
            continue

        if (
            abs(all_frac_coords[label, 0] - x) > 0.5
            or abs(all_frac_coords[label, 1] - y) > 0.5
            or abs(all_frac_coords[label, 2] - z) > 0.5
        ):
            label += possible_vals

        labels[point_idx] = label

    # get the unique labels
    unique_labels = np.unique(labels)
    # TODO: If passes through vacuum, set to last point?

    # SITUATION 1:
    # The atom's nearest neighbor is a translation of itself. The radius
    # must always be halfway between the two and the bond must be covalent
    if len(unique_labels) == 1:
        return bond_dist * 0.5, 0.5, 1, False

    # SITUATION 2:
    # The bond passes through labels that are not the current site or neighbor.
    # This means we either pass through a covalent/metallic bond or we pass through
    # another atom. In the later case, this probably isn't a valid radius and
    # we just return 0.5. In the former case, we return the maximum in the bond.

    bond_type = 0  # default to ionic
    # get site index and neighbor index
    non_vac = np.where(labels != possible_vals - 1)[0]
    site_idx = labels[non_vac[0]]
    neigh_idx = labels[non_vac[-1]] % possible_vals
    for label in unique_labels:
        # note interatomic interactions
        label = label % possible_vals
        if label == num_atoms + 1:
            bond_type = 1
            continue
        elif label == num_atoms + 2:
            bond_type = 2
            continue
        elif label == num_atoms + 3:
            # we have some vacuum. We treat it like an ionic system
            continue

        # note if a different atom is involved in the bond
        if label != site_idx and label != neigh_idx:
            bond_type = 3
            break
    # if there are other atoms interacting with this bond, it is probably not
    # valid. (nonbonding)
    if bond_type == 3:
        return bond_dist * 0.5, 0.5, 3, False

    if bond_type:
        use_maximum = True
        # create placeholders for best maxima
        radius_index = -1
        maxima_dist = 1.0e6
        # get local maxima that are covalent
        midpoint = (len(values) - 1) / 2
        for i in non_vac:
            value = values[i]
            label = labels[i]
            # skip points that aren't part of the covalent bond
            label = label % possible_vals
            if not label >= num_atoms:
                continue
            # check if the point is a maximum
            # BUGFIX: We don't allow the first or last point to be considered
            # maxima. If we allow that, the fraction will be refined to a point
            # outside the bond range
            if i == 0 or i == num_points - 1:
                continue
            if values[i - 1] <= value and value > values[i + 1]:
                # if the maximum is closer to the midpoint than previous points,
                # update our best distance
                dist = abs(i - midpoint)
                if dist < maxima_dist:
                    maxima_dist = dist
                    radius_index = i
        # make sure we found a maximum. If not, default to the third method which
        # finds the minimum closest to the last label belonging to the atom along
        # this line
        if radius_index == -1:
            bond_type = 0

    # SITUATION 3:
    # The atom is ionically bonded to its nearest neighbor. The radius is
    # at the first point that does not belong to this atom.
    # NOTE: If we have not labeled metals/electrides yet, this also captures
    # the situation where we treat metal features as separate from the atom
    if not bond_type:
        use_maximum = False
        midpoint = -1
        # find the first point that doesn't belong to the current atom
        for i in non_vac:
            label = labels[i]
            # skip points with no label. Doesn't typically happen but might if
            # the ELF is very low around an atom center
            if label == -1:
                continue
            if label != atom_idx:
                midpoint = i
                break
        radius_index = -1
        # get the minimum along the line closest to this point
        minima_dist = 1.0e6
        for i in non_vac:
            value = values[i]
            label = labels[i]
            # BUGFIX: We don't allow the first or last point to be considered
            # minima. If we allow that, the minimum will be refined to a point
            # outside the bond ranged.
            if i == 0 or i == num_points - 1:
                continue
            # check if the point is a minimum
            if values[i - 1] >= value and value < values[i + 1]:
                # if the minimum is closer to the midpoint than previous points,
                # update our best distance
                dist = abs(i - midpoint)
                if dist < minima_dist:
                    minima_dist = dist
                    radius_index = i

    # Situation 4: If we've still failed to find a radius, we are likely using
    # too few valence electrons and have no core/shell around our atom. In this
    # case we default to a radius halfway between the atoms which in many cases is
    # unreasonable
    if radius_index == -1 or radius_index == 0:
        return bond_dist * 0.5, 0.5, 3, True

    # Now refine the radius reusing already-computed values[radius_index]
    ci = ax + radius_index * sx
    cj = ay + radius_index * sy
    ck = az + radius_index * sz
    current_value = values[radius_index]
    resolution = 1e-8  # angstroms
    n = round(math.log(resolution * line_res) / math.log(0.5))
    step_mult = 1.0
    i = 0
    while i < n:
        step_mult *= 0.5
        dx = sx * step_mult
        dy = sy * step_mult
        dz = sz * step_mult
        ui, uj, uk = ci + dx, cj + dy, ck + dz
        di, dj, dk = ci - dx, cj - dy, ck - dz
        up_val = interp_spline(ui, uj, uk, data)
        down_val = interp_spline(di, dj, dk, data)
        if use_maximum:
            if up_val > current_value and up_val >= down_val:
                current_value = up_val
                ci, cj, ck = ui, uj, uk
                radius_index += step_mult
            elif down_val > current_value:
                current_value = down_val
                ci, cj, ck = di, dj, dk
                radius_index -= step_mult
        else:
            if up_val < current_value and up_val <= down_val:
                current_value = up_val
                ci, cj, ck = ui, uj, uk
                radius_index += step_mult
            elif down_val < current_value:
                current_value = down_val
                ci, cj, ck = di, dj, dk
                radius_index -= step_mult
        i += 1

    # We now have a refined radius. Calculate the actual bond distance
    bond_frac = radius_index / (num_points - 1)

    return bond_dist * bond_frac, bond_frac, bond_type, False


@njit(cache=True, parallel=True)
def get_all_atom_elf_radii(
    site_indices,
    neigh_indices,
    site_frac_coords,
    neigh_frac_coords,
    neigh_dists,
    reversed_bonds,
    data,
    labels,
    label_map,
    equivalent_atoms,
):

    # create array to store radii
    atomic_radii = np.empty(len(site_indices), dtype=np.float64)
    bond_fracs = np.empty(len(site_indices), dtype=np.float64)
    radius_type = np.empty(len(site_indices), dtype=np.int64)
    # radius types:
    # 0 - ionic
    # 1 - covalent
    # 2 - metallic
    # 3 - nonbonding

    n_failed = 0
    for pair_idx in prange(len(site_indices)):
        site_idx = site_indices[pair_idx]
        neigh_idx = neigh_indices[pair_idx]
        bond_dist = neigh_dists[pair_idx]
        if equivalent_atoms[site_idx] == equivalent_atoms[neigh_idx]:
            atomic_radii[pair_idx] = bond_dist * 0.5
            bond_fracs[pair_idx] = 0.5
            radius_type[pair_idx] = 1
            continue

        site_frac = site_frac_coords[site_idx]
        neigh_frac = neigh_frac_coords[pair_idx]
        radius, frac, rad_type, failed = get_elf_radius(
            data,
            labels,
            site_idx,
            site_frac,
            neigh_frac,
            site_frac_coords,
            label_map,
            bond_dist,
        )
        if failed:
            n_failed += 1
        if reversed_bonds[pair_idx]:
            radius = bond_dist - radius
            frac = 1 - frac
        atomic_radii[pair_idx] = radius
        bond_fracs[pair_idx] = frac
        radius_type[pair_idx] = rad_type

    if n_failed > 0:
        print(
            """At least one atoms radius could not be calculated. This is usually
              due to the atom having no core electrons, likely caused by the use
              of too small of a pseudopotential. The radius will default to 1/2 the bond length"""
        )

    assert (
        bond_fracs.min() >= 0.0 and bond_fracs.max() <= 1.0
    ), "Major failure while finding bond fraction"

    return atomic_radii, bond_fracs, radius_type
