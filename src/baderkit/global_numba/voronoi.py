# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

###############################################################################
# Plane related functions
###############################################################################


@njit(fastmath=True, inline="always", cache=True)
def get_plane_dist(
    point: NDArray,
    plane_equation: NDArray,
):
    """
    Gets the signed distance of a point from a plane

    Args:
        point (ArrayLike):
            A point in cartesian coordinates to compare with a plane
        plane_equation (ArrayLike):
            The plane equation (A*x+b <= 0)

    Returns:
        The distance of the point to the plane.
    """

    a, b, c, d = plane_equation
    x, y, z = point
    value_of_plane_equation = round(a * x + b * y + c * z + d, 12)
    # negative value is "below" (opposite normal)
    return value_of_plane_equation


@njit(parallel=True, cache=True)
def get_planes_on_surface(
    plane_equations,
    vertices,
    tol=1e-12,
):
    important_planes = np.zeros(len(plane_equations), dtype=np.bool_)

    for plane_idx in prange(len(plane_equations)):
        a, b, c, d = plane_equations[plane_idx]
        onplane = 0
        for x, y, z in vertices:
            value = x * a + y * b + z * c + d
            if abs(value) > tol:
                continue
            onplane += 1
            if onplane == 3:
                important_planes[plane_idx] = True
                break

    return important_planes


@njit(cache=True)
def cube_fraction_under_plane(plane_vector, d):
    """
    Calculates the volume of the intersection of a unit cube [0,1]^3
    and the halfspace a*x + b*y + c*z + d <= 0 using pure scalar math.
    """
    d = -d
    a = plane_vector[0]
    b = plane_vector[1]
    c = plane_vector[2]

    if a < 0.0:
        a = -a
        d += a
    if b < 0.0:
        b = -b
        d += b
    if c < 0.0:
        c = -c
        d += c

    c0 = 0.0
    c1 = 0.0
    c2 = 0.0
    n = 0
    denom = 1.0
    if a == 0.0:
        if d < 0.0:
            return 0.0
    else:
        c0 = a
        n = 1
        denom = a
    if b == 0.0:
        if d < 0.0:
            return 0.0
    else:
        if n == 0:
            c0 = b
            n = 1
            denom = b
        else:
            c1 = b
            n = 2
            denom *= 2.0 * b
    if c == 0.0:
        if d < 0.0:
            return 0.0
    else:
        if n == 0:
            c0 = c
            n = 1
            denom = c
        elif n == 1:
            c1 = c
            n = 2
            denom *= 2.0 * c
        else:
            c2 = c
            n = 3
            denom *= 3.0 * c

    if n == 0:
        return 1.0 if d <= 0.0 else 0.0

    volume = 0.0
    if n == 1:
        if d > 0.0:
            volume += d
        t = d - c0
        if t > 0.0:
            volume -= t
    elif n == 2:
        if d > 0.0:
            volume += d * d
        t = d - c0
        if t > 0.0:
            volume -= t * t
        t = d - c1
        if t > 0.0:
            volume -= t * t
        t = d - c0 - c1
        if t > 0.0:
            volume += t * t
    else:
        if d > 0.0:
            volume += d * d * d
        t = d - c0
        if t > 0.0:
            volume -= t * t * t
        t = d - c1
        if t > 0.0:
            volume -= t * t * t
        t = d - c2
        if t > 0.0:
            volume -= t * t * t
        t = d - c0 - c1
        if t > 0.0:
            volume += t * t * t
        t = d - c0 - c2
        if t > 0.0:
            volume += t * t * t
        t = d - c1 - c2
        if t > 0.0:
            volume += t * t * t
        t = d - c0 - c1 - c2
        if t > 0.0:
            volume -= t * t * t

    volume /= denom
    return min(1.0, max(0.0, abs(round(volume, 12))))


@njit(parallel=True, cache=True)
def get_cell_wrapped_voronoi(plane_points, plane_vectors, site_indices, tol=1e-12):
    num_sites = len(np.unique(site_indices))
    # get transformations to nearby unit cells. We put the self transform first
    # as this is generally the most likely to contain voxels
    transformations = np.empty((27, 3), dtype=np.int64)
    transformations[0] = (0, 0, 0)
    idx = 0
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                idx += 1
                transformations[idx] = (i, j, k)

    # now, for each plane we transform it, check if it includes all or none of
    # the vertices, and record if we want to keep it or not
    all_site_indices = np.empty(len(site_indices) * 27, dtype=np.uint16)
    all_transforms = np.empty(len(site_indices) * 27, dtype=np.uint8)
    all_plane_points = np.empty((len(site_indices) * 27, 3), dtype=np.float64)
    all_plane_vectors = np.empty((len(site_indices) * 27, 3), dtype=np.float64)
    all_plane_volumes = np.empty(len(site_indices) * 27, dtype=np.float64)
    discard_planes = np.zeros(len(site_indices) * 27, dtype=np.bool_)
    discard_trans = np.zeros(num_sites * 27, dtype=np.bool_)
    for plane_idx in prange(len(plane_points)):
        site_idx = site_indices[plane_idx]
        point = plane_points[plane_idx]
        vector = plane_vectors[plane_idx]
        # round for stability
        vector = np.round(vector, 12)
        a, b, c = vector
        for trans_idx, transformation in enumerate(transformations):
            all_plane_idx = plane_idx * 27 + trans_idx
            trans_point = point + transformation
            # calculate the portion of the unit cell underneath this plane
            d = np.dot(-vector, trans_point)
            volume = cube_fraction_under_plane(
                vector,
                d,
            )

            if volume == 0:
                # if all_above:
                # no section of the grid is inside this site/transforms partitioning
                # and we want to remove all of them
                comb_idx = site_idx * 27 + trans_idx
                discard_trans[comb_idx] = True

            elif volume == 1.0:
                # elif all_under:
                # we can discard this plane as the entire unit cell is beneath it
                discard_planes[all_plane_idx] = True

            else:
                # Reuse already-computed volume (avoids duplicate cube_fraction call)
                all_site_indices[all_plane_idx] = site_idx
                all_transforms[all_plane_idx] = trans_idx
                all_plane_points[all_plane_idx] = trans_point
                all_plane_vectors[all_plane_idx] = vector
                all_plane_volumes[all_plane_idx] = volume

    # Next we loop over again to remove any planes whose entire transformation is
    # lost
    for plane_idx in prange(len(plane_points)):
        site_idx = site_indices[plane_idx]
        for trans_idx, transformation in enumerate(transformations):
            comb_idx = site_idx * 27 + trans_idx
            if discard_trans[comb_idx]:
                all_plane_idx = plane_idx * 27 + trans_idx
                discard_planes[all_plane_idx] = True
    # remove planes we don't need
    plane_indices = np.where(~discard_planes)[0]
    all_site_indices = all_site_indices[plane_indices]
    all_transforms = all_transforms[plane_indices]
    all_plane_points = all_plane_points[plane_indices]
    all_plane_vectors = all_plane_vectors[plane_indices]
    all_plane_volumes = all_plane_volumes[plane_indices]

    return (
        all_site_indices,
        all_transforms,
        all_plane_points,
        all_plane_vectors,
        all_plane_volumes,
    )


###############################################################################
# Symmetry and bonding functions
###############################################################################


@njit(cache=True)
def find_site_in_tol(
    chunked_coords,
    site_coords,
    tol,
    shape=None,
):
    sx = site_coords[0]
    sy = site_coords[1]
    sz = site_coords[2]
    tol_sq = tol * tol
    index = -1
    best_dist_sq = np.inf
    in_tol = False
    for j in range(chunked_coords.shape[0]):
        dx = chunked_coords[j, 0] - sx
        dy = chunked_coords[j, 1] - sy
        dz = chunked_coords[j, 2] - sz
        if shape is not None:
            dx -= shape[0] * np.round(dx / shape[0])
            dy -= shape[1] * np.round(dy / shape[1])
            dz -= shape[2] * np.round(dz / shape[2])
        dist_sq = dx * dx + dy * dy + dz * dz
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            index = j
        if dist_sq < tol_sq:
            in_tol = True

    return index, in_tol


@njit(cache=True)
def get_canonical_displacement(bond_displacement, tol=1e-12):
    # preserve components that are exactly ±1 (within tolerance)
    preserve = np.zeros(3, dtype=np.int64)
    for i in range(3):
        if abs(abs(bond_displacement[i]) - 1.0) < tol:
            preserve[i] = 1 if bond_displacement[i] > 0 else -1

    # wrap into cell
    bond_displacement -= np.round(bond_displacement)

    # quantize to tolerance
    v = np.round(bond_displacement / tol).astype(np.int64)

    # restore preserved ±1 directions
    for i in range(3):
        if preserve[i] != 0:
            v[i] = preserve[i]

    # choose lexicographically positive representative
    if v[0] < 0 or (v[0] == 0 and v[1] < 0) or (v[0] == 0 and v[1] == 0 and v[2] < 0):
        v[0] = -v[0]
        v[1] = -v[1]
        v[2] = -v[2]

    return v


@njit(cache=True)
def get_canonical_bond(
    site_idx,
    neigh_idx,
    neigh_coords,
    all_frac_coords,
    equivalent_atoms,
    rotation_matrices,
    translation_vectors,
    included_ops,
    pair_dist,
    tol,
):

    # get frac coords for the site
    site_coords = all_frac_coords[site_idx]

    # create a placeholder for the best canonical bond
    best_rep = np.full(7, np.iinfo(np.int64).max, dtype=np.int64)

    # initially use the current site/neighbor pair
    if equivalent_atoms[site_idx] <= equivalent_atoms[neigh_idx]:
        best_rep[0] = 0  # bond is not inverted
        best_rep[1] = equivalent_atoms[site_idx]
        best_rep[2] = equivalent_atoms[neigh_idx]
    else:
        best_rep[0] = 1  # bond is inverted
        best_rep[2] = equivalent_atoms[site_idx]
        best_rep[1] = equivalent_atoms[neigh_idx]
    best_rep[3:6] = get_canonical_displacement(neigh_coords - site_coords, tol)
    # get quantized pair distance to retain information on bond length
    best_rep[6] = round(pair_dist / tol)

    # iterate over valid symmetry operations
    for trans_idx, valid in enumerate(included_ops):
        # skip operations that don't transform to the lowest index equivalent atom
        # (checked ahead of time for speed)
        if not valid:
            continue

        # get transformed site and neighbor
        matrix = rotation_matrices[trans_idx]
        vector = translation_vectors[trans_idx]

        trans_site_coords = matrix @ site_coords + vector
        trans_neigh_coords = matrix @ neigh_coords + vector

        # get the displacement vector
        displacement = trans_neigh_coords - trans_site_coords

        # canonize
        displacement = get_canonical_displacement(displacement, tol)

        # check if this is a better representation than the current one
        if displacement[0] > best_rep[3]:
            continue
        elif displacement[1] > best_rep[4]:
            continue
        elif displacement[2] > best_rep[5]:
            continue

        # if we're still here, this is equal or better than the best rep
        best_rep[3:6] = displacement

    # Choose unique canonical representative
    return best_rep


@njit(parallel=True, cache=True)
def get_canonical_bonds(
    site_indices,
    neigh_indices,
    neigh_coords,
    equivalent_atoms,
    all_frac_coords,
    rotation_matrices,
    translation_vectors,
    pair_dists,
    shape,
    tol,  # in voxel coords
):
    # get voxel coords
    chunked_coords = np.round(all_frac_coords * shape).astype(np.int64)

    # first, we narrow down the symmetry operations by including only those that
    # map to the lowest index equivalent atom
    unique_sites = np.unique(site_indices)
    unique_map = np.empty(unique_sites[-1] + 1, dtype=np.uint16)
    unique_map[unique_sites] = np.arange(len(unique_sites))

    symm_op_mask = np.zeros(
        (len(unique_sites), len(translation_vectors)), dtype=np.bool_
    )
    n_failed = 0
    for unique_idx in prange(len(unique_sites)):
        site_idx = unique_sites[unique_idx]
        equiv_idx = equivalent_atoms[site_idx]
        site_coords = all_frac_coords[site_idx]
        for op_idx in range(len(translation_vectors)):
            matrix = rotation_matrices[op_idx]
            vector = translation_vectors[op_idx]
            trans_site_coords = matrix @ site_coords + vector
            trans_site_coords %= 1
            trans_site_coords *= shape
            new_idx, in_tol = find_site_in_tol(
                chunked_coords,
                trans_site_coords,
                tol,
                shape,
            )
            if not in_tol:
                n_failed += 1
            if new_idx == equiv_idx:
                symm_op_mask[unique_idx, op_idx] = True

    if n_failed > 0:
        print("WARNING: Bond symmetry is unstable. Check results with care.")
    # create an array to store canonical bonds
    canonical_bonds = np.empty((len(site_indices), 7), dtype=np.int64)

    # each row is in order of:
    # 1. whether or not the canonical rep is the reverse of the original bond
    # 2. The lower site index in the bond
    # 3. The higher site index in the bond
    # 4-6. integer representations of the lowest displacement vector

    for bond_idx in prange(len(site_indices)):
        site_idx = site_indices[bond_idx]
        neigh_idx = neigh_indices[bond_idx]
        neigh_coord = neigh_coords[bond_idx]
        pair_dist = pair_dists[bond_idx]
        included_ops = symm_op_mask[unique_map[site_idx]]

        canonical_bonds[bond_idx] = get_canonical_bond(
            site_idx=site_idx,
            neigh_idx=neigh_idx,
            neigh_coords=neigh_coord,
            all_frac_coords=all_frac_coords,
            equivalent_atoms=equivalent_atoms,
            rotation_matrices=rotation_matrices,
            translation_vectors=translation_vectors,
            included_ops=included_ops,
            pair_dist=pair_dist,
            tol=tol,
        )

    return canonical_bonds


@njit(parallel=True, cache=True)
def generate_symmetric_bonds(
    site_indices,
    neigh_indices,
    neigh_coords,
    bond_types,
    all_frac_coords,
    fracs,
    rotation_matrices,
    translation_vectors,
    shape,
    frac2cart,
    tol,
):

    # create an array to store all bond information
    # site, neighbor, plane equation
    n_transforms = len(translation_vectors)
    all_bonds = np.empty((n_transforms * len(site_indices), 14), dtype=np.float64)

    chunked_coords = np.round(all_frac_coords * shape).astype(np.int64)

    n_failed = 0
    for pair_idx in prange(len(site_indices)):
        site_idx = site_indices[pair_idx]
        neigh_idx = neigh_indices[pair_idx]
        site_coord = all_frac_coords[site_idx]
        neigh_coord = neigh_coords[pair_idx]
        bond_type = bond_types[pair_idx]

        frac = fracs[pair_idx]

        bond_idx = pair_idx * n_transforms
        for trans_idx in range(n_transforms):
            matrix = rotation_matrices[trans_idx]
            vector = translation_vectors[trans_idx]
            trans_site_coord = matrix @ site_coord + vector
            trans_neigh_coord = matrix @ neigh_coord + vector

            site_image = np.floor(trans_site_coord).astype(np.int64)
            test_trans_site_coord = (trans_site_coord - site_image) * shape

            site_idx, in_tol = find_site_in_tol(
                chunked_coords=chunked_coords,
                site_coords=test_trans_site_coord,
                tol=tol,
                shape=shape,
            )
            if not in_tol:
                n_failed += 1

            trans_neigh_coord = trans_neigh_coord - site_image
            neigh_image = np.floor(trans_neigh_coord).astype(np.int64)
            test_trans_neigh_coord = (trans_neigh_coord - neigh_image) * shape

            neigh_idx, in_tol = find_site_in_tol(
                chunked_coords=chunked_coords,
                site_coords=test_trans_neigh_coord,
                tol=tol,
                shape=shape,
            )
            if not in_tol:
                n_failed += 1

            trans_site_coord = all_frac_coords[site_idx]
            trans_neigh_coord = all_frac_coords[neigh_idx] + neigh_image
            plane_vector = trans_neigh_coord - trans_site_coord
            full_cart_vector = plane_vector @ frac2cart
            dist = np.linalg.norm(full_cart_vector)
            plane_vector *= frac
            cart_vector = plane_vector @ frac2cart
            radius = np.linalg.norm(cart_vector)

            plane_point = plane_vector + trans_site_coord
            p_norm = np.linalg.norm(plane_vector)
            if p_norm > 0.0:
                plane_vector = plane_vector / p_norm
            all_bonds[bond_idx, 0] = site_idx
            all_bonds[bond_idx, 1] = neigh_idx
            all_bonds[bond_idx, 2] = radius
            all_bonds[bond_idx, 3] = dist
            all_bonds[bond_idx, 4] = bond_type
            all_bonds[bond_idx, 5:8] = plane_point
            all_bonds[bond_idx, 8:11] = plane_vector
            all_bonds[bond_idx, 11:] = trans_neigh_coord
            bond_idx += 1
    if n_failed > 0:
        print("WARNING: Bond symmetry is unstable. Check results with care.")

    return np.round(all_bonds, 12)
