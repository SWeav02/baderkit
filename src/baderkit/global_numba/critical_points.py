# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import (
    get_norm,
    wrap_point,
    wrap_point_w_shift,
)
from baderkit.global_numba.interpolation import (
    spline_grad_and_hess,
)
from baderkit.global_numba.transforms import (
    ALL_NEIGHBOR_TRANSFORMS,
    IMAGE_TO_INT,
    INT_TO_IMAGE,
)
from baderkit.global_numba.union_find import find_root, union

###############################################################################
# Ongrid saddle detection
###############################################################################


@njit(cache=True)
def estimate_voxel_extremum_periodic(
    data,
    i,
    j,
    k,
    lattice,
    find_max=False,
):
    """
    Estimate extremum (min or max) inside a skewed voxel centered at (i,j,k)
    using center + 6 face neighbors, with periodic boundary conditions.

    Parameters
    ----------
    data : 3D array
        Scalar field
    i, j, k : int
        Grid indices of center point
    lattice : (3,3) array
        Lattice vectors (unused here, kept for API consistency)
    find_max : bool
        If True, estimate maximum instead of minimum

    Returns
    -------
    val : float
        Estimated extremum value inside voxel
    """

    nx, ny, nz = data.shape

    # periodic indices
    ip = (i + 1) % nx
    im = (i - 1) % nx
    jp = (j + 1) % ny
    jm = (j - 1) % ny
    kp = (k + 1) % nz
    km = (k - 1) % nz

    # optionally flip sign for maxima
    sign = -1.0 if find_max else 1.0

    # center + neighbors (with sign applied)
    f0 = sign * data[i, j, k]

    f_px = sign * data[ip, j, k]
    f_nx = sign * data[im, j, k]

    f_py = sign * data[i, jp, k]
    f_ny = sign * data[i, jm, k]

    f_pz = sign * data[i, j, kp]
    f_nz = sign * data[i, j, km]

    # second derivatives
    d2x = f_px - 2.0 * f0 + f_nx
    d2y = f_py - 2.0 * f0 + f_ny
    d2z = f_pz - 2.0 * f0 + f_nz

    # first derivatives
    dx = 0.5 * (f_px - f_nx)
    dy = 0.5 * (f_py - f_ny)
    dz = 0.5 * (f_pz - f_nz)

    # numerical safety
    eps = 1e-12
    if abs(d2x) < eps:
        d2x = eps
    if abs(d2y) < eps:
        d2y = eps
    if abs(d2z) < eps:
        d2z = eps

    # quadratic minimizer (works for both via sign trick)
    alpha = -dx / d2x
    beta = -dy / d2y
    gamma = -dz / d2z

    # clamp to voxel
    if alpha > 0.5:
        alpha = 0.5
    elif alpha < -0.5:
        alpha = -0.5

    if beta > 0.5:
        beta = 0.5
    elif beta < -0.5:
        beta = -0.5

    if gamma > 0.5:
        gamma = 0.5
    elif gamma < -0.5:
        gamma = -0.5

    # evaluate quadratic
    val = (
        f0
        + dx * alpha
        + dy * beta
        + dz * gamma
        + 0.5 * (d2x * alpha * alpha + d2y * beta * beta + d2z * gamma * gamma)
    )

    # flip sign back if we computed a max
    return sign * val


@njit(parallel=True, fastmath=True, cache=True)
def edge_extrema_values(
    data,
    edge_mask,
    lattice,
    use_minima=True,
):
    """
    Compute extremum values on masked voxels.

    Parameters
    ----------
    data : 3D array
    edge_mask : 3D bool array
    lattice : (3,3)
    use_minima : bool
        If True -> minima, else maxima

    Returns
    -------
    out : 3D array
        Extremum values at masked points
    """

    nx, ny, nz = data.shape
    out = np.zeros((nx, ny, nz), dtype=np.float64)

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not edge_mask[i, j, k]:
                    continue

                out[i, j, k] = estimate_voxel_extremum_periodic(
                    data,
                    i,
                    j,
                    k,
                    lattice,
                    find_max=not use_minima,
                )

    return out


@njit(parallel=True, cache=True)
def find_ongrid_saddles(surface_mins, edge_mask, transforms, use_minima=False):
    nx, ny, nz = edge_mask.shape
    saddles = np.zeros((nx, ny, nz), dtype=np.bool_)

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not edge_mask[i, j, k]:
                    continue

                is_saddle = True
                value = surface_mins[i, j, k]
                for si, sj, sk in transforms:
                    ni, nj, nk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
                    if not edge_mask[ni, nj, nk]:
                        continue
                    neigh_val = surface_mins[ni, nj, nk]
                    if use_minima and neigh_val < value:
                        is_saddle = False
                        break
                    elif not use_minima and neigh_val > value:
                        is_saddle = False
                        break
                if is_saddle:
                    saddles[i, j, k] = True
    return saddles


def find_potential_saddle_points(
    data, edge_mask, lattice, transforms, use_minima=False
):
    surface_mins = edge_extrema_values(
        data=data, edge_mask=edge_mask, lattice=lattice, use_minima=use_minima
    )
    saddles = find_ongrid_saddles(
        surface_mins=surface_mins,
        edge_mask=edge_mask,
        transforms=transforms,
        use_minima=use_minima,
    )
    return saddles


###############################################################################
# Classifying Methods
###############################################################################


@njit(cache=True, inline="always")
def compute_signature(evals, eig_rel_tol):

    max_eval = 0.0
    for i in range(3):
        v = abs(evals[i])
        if v > max_eval:
            max_eval = v

    tol = eig_rel_tol * max_eval + 1e-14

    morse = 0
    n_flat = 0

    for i in range(3):
        lam = evals[i]

        if abs(lam) < tol:
            n_flat += 1
        elif lam < 0.0:
            morse += 1

    return morse, n_flat


@njit(cache=True)
def is_ongrid_saddle(
    data,
    i,
    j,
    k,
    nx,
    ny,
    nz,
    edge_mask,
    use_minima,
):
    # get initial value and label
    value = data[i, j, k]

    for si, sj, sk in ALL_NEIGHBOR_TRANSFORMS:
        # wrap around periodic edges
        ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)

        # skip points that aren't also on the edge
        if not edge_mask[ii, jj, kk]:
            continue

        neigh_value = data[ii, jj, kk]
        # check if a neighbor is a better saddle candidate
        if use_minima:
            if neigh_value < value:
                return False
        else:
            if neigh_value > value:
                return False

    return True


###############################################################################
# Critical Finding Methods
###############################################################################


@njit(inline="always", cache=True)
def get_extrema_saddle_connections(
    i,
    j,
    k,
    nx,
    ny,
    nz,
    data,
    labels,
    images,
    max_val,
    use_minima,
):

    # iterate over transforms
    label = labels[i, j, k]
    image = images[i, j, k]
    value = data[i, j, k]
    im, jm, km = INT_TO_IMAGE[image]

    for trans in range(ALL_NEIGHBOR_TRANSFORMS.shape[0]):
        # get shifts
        si = ALL_NEIGHBOR_TRANSFORMS[trans, 0]
        sj = ALL_NEIGHBOR_TRANSFORMS[trans, 1]
        sk = ALL_NEIGHBOR_TRANSFORMS[trans, 2]

        # wrap around periodic edges and store shift
        ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
            i + si, j + sj, k + sk, nx, ny, nz
        )
        # skip points with a higher value
        neigh_value = data[ii, jj, kk]
        neigh_label = labels[ii, jj, kk]
        if use_minima:
            if neigh_value > value:
                continue
        elif not use_minima:
            if neigh_value < value:
                continue
        else:
            if neigh_value == value and neigh_label > label:
                continue

        # get the label and image of this neighbor

        # update image to be relative to the current points transformation
        if ssi == 0 and ssj == 0 and ssk == 0:
            neigh_image = images[ii, jj, kk]
        else:
            neigh_image = images[ii, jj, kk]
            si1 = INT_TO_IMAGE[neigh_image, 0] + ssi
            sj1 = INT_TO_IMAGE[neigh_image, 1] + ssj
            sk1 = INT_TO_IMAGE[neigh_image, 2] + ssk
            neigh_image = IMAGE_TO_INT[si1, sj1, sk1]

        # note if this point belongs to a different basin
        if label != neigh_label or image != neigh_image:

            return (label, neigh_label, image, neigh_image)

    # if no neighbor was found, we just return a fake value
    return max_val, max_val, max_val, max_val


@njit(cache=True, parallel=True)
def get_saddle_connections(
    saddle_coords,
    data,
    labels: NDArray[np.int64],
    images: NDArray[np.int64],
    use_minima,
):
    nx, ny, nz = labels.shape
    # create an array to track connections between these points.
    # For each entry we will have:
    # 1: the lower label index
    # 2: the higher label index
    # 3: the connection image between basins
    # 4: whether or not the connection image is lower -> higher (0) or higher -> lower (1)
    saddle_connections = np.empty((len(saddle_coords), 4), dtype=np.int16)

    max_val = np.iinfo(np.int16).max
    for idx in prange(len(saddle_coords)):
        i, j, k = saddle_coords[idx]
        lower, higher, lower_shift, higher_shift = get_extrema_saddle_connections(
            i,
            j,
            k,
            nx,
            ny,
            nz,
            data,
            labels,
            images,
            max_val,
            use_minima,
        )
        saddle_connections[idx, 0] = lower
        saddle_connections[idx, 1] = higher
        saddle_connections[idx, 2] = lower_shift
        saddle_connections[idx, 3] = higher_shift
    return saddle_connections


@njit(cache=True)
def remove_adjacent_saddles(refined_vox, shape):
    n = len(refined_vox)
    unions = np.arange(n)
    sx = float(shape[0])
    sy = float(shape[1])
    sz = float(shape[2])
    inv_sx = 1.0 / sx
    inv_sy = 1.0 / sy
    inv_sz = 1.0 / sz
    limit = 1.0 + 1e-12
    for idx in range(n):
        f0 = refined_vox[idx, 0] * inv_sx
        f1 = refined_vox[idx, 1] * inv_sy
        f2 = refined_vox[idx, 2] * inv_sz
        v0 = refined_vox[idx, 0]
        v1 = refined_vox[idx, 1]
        v2 = refined_vox[idx, 2]
        for neigh_idx in range(idx + 1, n):
            nf0 = refined_vox[neigh_idx, 0] * inv_sx
            nf1 = refined_vox[neigh_idx, 1] * inv_sy
            nf2 = refined_vox[neigh_idx, 2] * inv_sz
            d0 = (nf0 - round(nf0 - f0)) * sx - v0
            d1 = (nf1 - round(nf1 - f1)) * sy - v1
            d2 = (nf2 - round(nf2 - f2)) * sz - v2
            if abs(d0) < limit and abs(d1) < limit and abs(d2) < limit:
                union(unions, idx, neigh_idx)
    roots = unions.copy()
    for i in range(n):
        roots[i] = find_root(unions, i)
    return np.flatnonzero(roots == np.arange(n))


@njit(cache=True)
def get_saddle_saddle_connections(
    saddle1_coords,
    saddle2_coords,
    neighbor_transforms: NDArray[np.int64],
    edge_mask: NDArray[np.uint8],
):
    nx, ny, nz = edge_mask.shape

    num_edges = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                ev = edge_mask[i, j, k]
                if ev == 1 or ev == 2 or ev == 6:
                    num_edges += 1
    num_edges += len(saddle1_coords) + len(saddle2_coords)

    # create an empty queue for storing which points are next
    queue = np.empty((num_edges, 3), dtype=np.uint32)

    # create arrays to store flood filled labels
    max_val = np.iinfo(np.int32).max
    flood_labels = np.full_like(edge_mask, max_val, dtype=np.int32)
    flood_images = np.full_like(edge_mask, 13, dtype=np.uint8)

    # seed saddles
    saddle_idx = 0
    saddle1_idx = 1
    saddle2_idx = -1
    for i, j, k in saddle1_coords:
        flood_labels[i, j, k] = saddle1_idx
        queue[saddle_idx] = (i, j, k)
        saddle1_idx += 1
        saddle_idx += 1
    for i, j, k in saddle2_coords:
        flood_labels[i, j, k] = saddle2_idx
        queue[saddle_idx] = (i, j, k)
        saddle2_idx -= 1
        saddle_idx += 1

    # create lists to store connections
    connections = []
    connection_coords = []
    queue_start = 0
    queue_end = saddle_idx

    while queue_start != queue_end:
        next_end = queue_end
        for edge_idx in range(queue_start, queue_end):
            i, j, k = queue[edge_idx]
            # get label and image
            label = flood_labels[i, j, k]
            mi, mj, mk = INT_TO_IMAGE[flood_images[i, j, k]]

            # iterate over each neighbor. if unlabeled, assign it the same label
            # if labeled, note a new connection
            for trans, (si, sj, sk) in enumerate(neighbor_transforms):
                # get the neighbor
                ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
                    i + si, j + sj, k + sk, nx, ny, nz
                )
                # skip points that can't be part of our connections
                if not edge_mask[ii, jj, kk] in (1, 2, 6):
                    continue

                # get the label of the neighbor
                neigh_label = flood_labels[ii, jj, kk]

                # get total image of the current path
                mi1 = mi + ssi
                mj1 = mj + ssj
                mk1 = mk + ssk

                shift = IMAGE_TO_INT[mi1, mj1, mk1]

                # if unlabeled, label immediately
                if neigh_label == max_val:
                    flood_labels[ii, jj, kk] = label
                    flood_images[ii, jj, kk] = shift
                    queue[next_end] = (ii, jj, kk)
                    next_end += 1
                # skip points that are both the same type of saddle
                elif (
                    (neigh_label < 0 and label < 0)
                    or (neigh_label > 0 and label > 0)
                    or (neigh_label == label)
                ):
                    continue

                else:
                    # this point belongs to a different saddle
                    # get this points image
                    ni, nj, nk = INT_TO_IMAGE[flood_images[ii, jj, kk]]
                    bi = mi1 - ni
                    bj = mj1 - nj
                    bk = mk1 - nk

                    # order from saddle1 to saddle2
                    if label > 0 and neigh_label < 0:
                        best_image = IMAGE_TO_INT[bi, bj, bk]
                        lower = abs(label) - 1
                        upper = abs(neigh_label) - 1

                    elif label < 0 and neigh_label > 0:
                        best_image = IMAGE_TO_INT[-bi, -bj, -bk]
                        lower = abs(neigh_label) - 1
                        upper = abs(label) - 1
                    else:
                        # we should never have the same label or two labels
                        # with the same sign
                        continue

                    connections.append(
                        (
                            lower,
                            upper,
                            best_image,
                        )
                    )
                    # add coord
                    connection_coords.append(queue[edge_idx])
        queue_start = queue_end
        queue_end = next_end

    return connections, connection_coords


###############################################################################
# Newton Refinement
###############################################################################


@njit(cache=True, fastmath=True, inline="always")
def clamp_step(dx, max_step):
    step_norm = get_norm(dx[0], dx[1], dx[2])
    if step_norm < 1e-8:
        return dx, False

    # scale = min(1.0, max_step / (step_norm + 1e-12))
    # scale = scale**0.5
    # return dx * scale, True
    dx *= min(1.0, max_step / (step_norm + 1e-12))
    return dx, True


@njit(cache=True, fastmath=True, inline="always")
def outside_voxel(coord, vmin, vmax):
    return (
        coord[0] < vmin[0]
        or coord[1] < vmin[1]
        or coord[2] < vmin[2]
        or coord[0] > vmax[0]
        or coord[1] > vmax[1]
        or coord[2] > vmax[2]
    )


@njit(cache=True, inline="always")
def newton_step_regularized(
    g,
    H,
    eig_rel_tol,
):
    evals, vecs = np.linalg.eigh(H)

    # ----------------------------------
    # Scale-aware tolerance with floor
    # ----------------------------------
    max_eval = 0.0
    for i in range(3):
        v = abs(evals[i])
        if v > max_eval:
            max_eval = v

    # Absolute floor for degeneracy
    tol = eig_rel_tol * max_eval + 1e-14

    dx = np.zeros(3)
    flat_dirs = 0

    # ----------------------------------
    # Build step in eigenbasis
    # ----------------------------------
    for i in range(3):

        lam = evals[i]

        vi0 = vecs[0, i]
        vi1 = vecs[1, i]
        vi2 = vecs[2, i]

        # Project gradient onto eigenvector
        gi = g[0] * vi0 + g[1] * vi1 + g[2] * vi2

        # ----------------------------------
        # Prevent Movement along flat directions
        # ----------------------------------
        if abs(lam) < tol:
            flat_dirs += 1
            continue

        # ----------------------------------
        # Standard Newton step
        # ----------------------------------
        scale = -(gi / lam)

        dx[0] += scale * vi0
        dx[1] += scale * vi1
        dx[2] += scale * vi2

    return dx, flat_dirs, evals


@njit(cache=True, fastmath=True)
def newton_refine(
    coord,
    data,
    inv_G,
    max_change,
    max_iter,
    grad_rel_tol,
    h,
    eig_rel_tol,
):
    nx, ny, nz = data.shape
    max_step = 0.25 * min(nx, ny, nz)

    coord = coord.astype(np.float64)

    voxel_min = coord - max_change
    voxel_max = coord + max_change

    converged = False

    for _ in range(max_iter):

        # -----------------------------
        # Gradient + Hessian
        # -----------------------------
        g, H = spline_grad_and_hess(coord, data, h)

        gnorm = np.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])

        # -----------------------------
        # Newton step + spectrum (single eigensolve)
        # -----------------------------
        dx, flat_dirs, evals = newton_step_regularized(
            g,
            H,
            eig_rel_tol,
        )

        # -----------------------------
        # Curvature-scaled gradient tolerance
        # -----------------------------
        H_scale = np.max(np.abs(evals))
        H_scale = max(H_scale, 1e-12)

        grad_tol_scaled = grad_rel_tol * H_scale + 1e-14

        # -----------------------------
        # Gradient-based convergence
        # -----------------------------
        if gnorm < grad_tol_scaled:
            converged = True
            break

        # -----------------------------
        # Fully flat → require small gradient
        # -----------------------------
        if flat_dirs == 3:
            if gnorm < grad_tol_scaled:
                converged = True
                break

        # -----------------------------
        # Clamp step
        # -----------------------------
        dx, ok = clamp_step(dx, max_step)
        if not ok:
            break

        # -----------------------------
        # Update
        # -----------------------------
        coord[0] += dx[0]
        coord[1] += dx[1]
        coord[2] += dx[2]

        # -----------------------------
        # Stay inside voxel window
        # -----------------------------
        if outside_voxel(coord, voxel_min, voxel_max):
            break

    # -----------------------------
    # Final classification
    # -----------------------------

    morse, n_flat = compute_signature(evals, eig_rel_tol)

    # -----------------------------
    # Encode classification
    # -----------------------------
    rank = 3 - n_flat

    if rank == 0:
        ctype = 30

    elif rank == 1:
        if morse == 0:
            ctype = 10  # valley
        else:
            ctype = 11  # ridge

    elif rank == 2:
        if morse == 0:
            ctype = 20
        elif morse == 1:
            ctype = 21
        else:
            ctype = 22

    else:
        ctype = morse

    return coord, converged, ctype


@njit(parallel=True, cache=True)
def refine_critical_points(
    critical_coords,
    data,
    matrix,
    target_indices,
    max_change=0.5,  # in Ang
    max_iter=30,
    grad_tol=1e-2,
    h=0.5,
    eig_rel_tol=1e-02,
):
    shape = np.array(data.shape, dtype=np.int64)
    nx, ny, nz = shape
    # convert max change to approximate number of voxels
    a = np.linalg.norm(matrix[0])
    b = np.linalg.norm(matrix[1])
    c = np.linalg.norm(matrix[2])
    max_vox = int(
        round(max((max_change / a) * nx, (max_change / b) * ny, (max_change / c) * nz))
    )

    G = matrix @ matrix.T
    inv_G = np.linalg.inv(G)

    # create arrays to store partial coordinates
    refined_coords = np.empty_like(critical_coords, dtype=np.float64)
    successes = np.zeros(len(critical_coords), dtype=np.bool_)
    ctypes = np.empty(len(critical_coords), dtype=np.int64)

    for coord_idx in prange(len(critical_coords)):
        coord = critical_coords[coord_idx]
        # refine
        new_coord, success, ctype = newton_refine(
            coord,
            data,
            inv_G,
            max_vox,
            max_iter,
            grad_tol,
            h,
            eig_rel_tol,
        )
        ctypes[coord_idx] = ctype
        # calculate distance
        initial_cart = (coord / shape) @ matrix
        new_cart = (new_coord / shape) @ matrix
        dist = np.linalg.norm(new_cart - initial_cart)
        if success and ctype in target_indices and dist <= max_change:
            successes[coord_idx] = True
            refined_coords[coord_idx] = new_coord
        else:
            refined_coords[coord_idx] = coord

    return refined_coords, successes, ctypes
