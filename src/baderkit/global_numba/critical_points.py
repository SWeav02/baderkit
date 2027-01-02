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
    interp_spline,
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
    vacuum_label,
    use_minima,
):

    # iterate over transforms
    label = labels[i, j, k]
    if label == vacuum_label:
        return max_val, max_val, max_val, max_val
    image = images[i, j, k]
    if image >= 27:
        return max_val, max_val, max_val, max_val
    value = data[i, j, k]

    for trans in range(ALL_NEIGHBOR_TRANSFORMS.shape[0]):
        # get shifts
        si = ALL_NEIGHBOR_TRANSFORMS[trans, 0]
        sj = ALL_NEIGHBOR_TRANSFORMS[trans, 1]
        sk = ALL_NEIGHBOR_TRANSFORMS[trans, 2]

        # wrap around periodic edges and store shift
        ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
            i + si, j + sj, k + sk, nx, ny, nz
        )
        neigh_label = labels[ii, jj, kk]
        if neigh_label == vacuum_label:
            continue
        # skip points with a higher/lower value
        neigh_value = data[ii, jj, kk]
        if use_minima:
            if neigh_value > value:
                continue
        else:
            if neigh_value < value:
                continue

        # get the label and image of this neighbor
        neigh_image = images[ii, jj, kk]
        if neigh_image >= 27:
            continue

        # update image to be relative to the current points transformation
        if ssi != 0 or ssj != 0 or ssk != 0:
            si1 = INT_TO_IMAGE[neigh_image, 0] + ssi
            sj1 = INT_TO_IMAGE[neigh_image, 1] + ssj
            sk1 = INT_TO_IMAGE[neigh_image, 2] + ssk
            if si1 < -1 or si1 > 1 or sj1 < -1 or sj1 > 1 or sk1 < -1 or sk1 > 1:
                continue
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
    vacuum_label: int = -1,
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
            vacuum_label,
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

                if mi1 < -1 or mi1 > 1 or mj1 < -1 or mj1 > 1 or mk1 < -1 or mk1 > 1:
                    continue

                shift = IMAGE_TO_INT[mi1, mj1, mk1]

                # if unlabeled, label immediately
                if neigh_label == max_val:
                    if next_end >= queue.shape[0]:
                        continue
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
                    nimg = flood_images[ii, jj, kk]
                    if nimg >= 27:
                        continue
                    ni, nj, nk = INT_TO_IMAGE[nimg]
                    bi = mi1 - ni
                    bj = mj1 - nj
                    bk = mk1 - nk

                    if bi < -1 or bi > 1 or bj < -1 or bj > 1 or bk < -1 or bk > 1:
                        continue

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


###############################################################################
# Curved 1D Morse Integral Path Tracing (RK2 in Voxel Space)
###############################################################################


@njit(cache=True, fastmath=True, inline="always")
def _spline_grad(px, py, pz, data, h):
    inv_2h = 1.0 / (2.0 * h)
    gx = (
        interp_spline(px + h, py, pz, data, False)
        - interp_spline(px - h, py, pz, data, False)
    ) * inv_2h
    gy = (
        interp_spline(px, py + h, pz, data, False)
        - interp_spline(px, py - h, pz, data, False)
    ) * inv_2h
    gz = (
        interp_spline(px, py, pz + h, data, False)
        - interp_spline(px, py, pz - h, data, False)
    ) * inv_2h
    return gx, gy, gz


@njit(cache=True, fastmath=True)
def trace_gradient_path(
    start_vox,
    dir_x,
    dir_y,
    dir_z,
    data,
    extrema_frac,
    shape,
    ascend,
    h=0.25,
    step_vox=0.15,
    max_steps=400,
):
    """
    Integrate +/- grad(f)/||grad(f)|| from a saddle point along an initial unit
    direction in continuous unwrapped voxel space using midpoint RK2.
    Returns (path_frac, n_pts, target_ext_idx, shift_x, shift_y, shift_z).
    """
    nx, ny, nz = shape[0], shape[1], shape[2]
    fx_scale = 1.0 / float(nx)
    fy_scale = 1.0 / float(ny)
    fz_scale = 1.0 / float(nz)
    sign = 1.0 if ascend else -1.0

    path = np.empty((max_steps + 2, 3), dtype=np.float64)
    px = start_vox[0]
    py = start_vox[1]
    pz = start_vox[2]
    path[0, 0] = px * fx_scale
    path[0, 1] = py * fy_scale
    path[0, 2] = pz * fz_scale

    # Kick off slightly along the saddle eigenvector
    dnorm = np.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
    if dnorm < 1e-12:
        return path, 1, -1, 0, 0, 0
    inv_d = 1.0 / dnorm
    px += step_vox * dir_x * inv_d
    py += step_vox * dir_y * inv_d
    pz += step_vox * dir_z * inv_d

    path[1, 0] = px * fx_scale
    path[1, 1] = py * fy_scale
    path[1, 2] = pz * fz_scale
    n_pts = 2

    prev_val = interp_spline(px, py, pz, data, False)
    n_ext = extrema_frac.shape[0]
    snap_d2 = 0.6 * 0.6

    target_idx = -1
    sh_x = 0
    sh_y = 0
    sh_z = 0

    for _ in range(max_steps):
        # Check proximity to any extremum (using minimum-image in voxel coords)
        best_d2 = snap_d2
        best_e = -1
        bsx = bsy = bsz = 0
        fpx = px * fx_scale
        fpy = py * fy_scale
        fpz = pz * fz_scale
        for e in range(n_ext):
            df0 = extrema_frac[e, 0] - fpx
            df1 = extrema_frac[e, 1] - fpy
            df2 = extrema_frac[e, 2] - fpz
            s0 = -round(df0)
            s1 = -round(df1)
            s2 = -round(df2)
            vx = (df0 + s0) * nx
            vy = (df1 + s1) * ny
            vz = (df2 + s2) * nz
            d2 = vx * vx + vy * vy + vz * vz
            if d2 < best_d2:
                best_d2 = d2
                best_e = e
                bsx = int(s0)
                bsy = int(s1)
                bsz = int(s2)
        if best_e >= 0:
            target_idx = best_e
            sh_x = bsx
            sh_y = bsy
            sh_z = bsz
            path[n_pts - 1, 0] = extrema_frac[best_e, 0] + bsx
            path[n_pts - 1, 1] = extrema_frac[best_e, 1] + bsy
            path[n_pts - 1, 2] = extrema_frac[best_e, 2] + bsz
            break

        g1x, g1y, g1z = _spline_grad(px, py, pz, data, h)
        g1x *= sign
        g1y *= sign
        g1z *= sign
        n1 = np.sqrt(g1x * g1x + g1y * g1y + g1z * g1z)
        if n1 < 1e-8:
            break
        inv_n1 = 1.0 / n1
        k1x = g1x * inv_n1
        k1y = g1y * inv_n1
        k1z = g1z * inv_n1

        mx = px + 0.5 * step_vox * k1x
        my = py + 0.5 * step_vox * k1y
        mz = pz + 0.5 * step_vox * k1z

        g2x, g2y, g2z = _spline_grad(mx, my, mz, data, h)
        g2x *= sign
        g2y *= sign
        g2z *= sign
        n2 = np.sqrt(g2x * g2x + g2y * g2y + g2z * g2z)
        if n2 < 1e-8:
            npx = px + step_vox * k1x
            npy = py + step_vox * k1y
            npz = pz + step_vox * k1z
        else:
            inv_n2 = 1.0 / n2
            npx = px + step_vox * g2x * inv_n2
            npy = py + step_vox * g2y * inv_n2
            npz = pz + step_vox * g2z * inv_n2

        cur_val = interp_spline(npx, npy, npz, data, False)
        if ascend and cur_val < prev_val - 1e-8:
            break
        if (not ascend) and cur_val > prev_val + 1e-8:
            break

        px, py, pz = npx, npy, npz
        prev_val = cur_val
        path[n_pts, 0] = px * fx_scale
        path[n_pts, 1] = py * fy_scale
        path[n_pts, 2] = pz * fz_scale
        n_pts += 1

    # If we stopped very near an extremum without snapping, snap to nearest within 1.5 vox
    if target_idx < 0:
        best_d2 = 1.5 * 1.5
        fpx = px * fx_scale
        fpy = py * fy_scale
        fpz = pz * fz_scale
        for e in range(n_ext):
            df0 = extrema_frac[e, 0] - fpx
            df1 = extrema_frac[e, 1] - fpy
            df2 = extrema_frac[e, 2] - fpz
            s0 = -round(df0)
            s1 = -round(df1)
            s2 = -round(df2)
            vx = (df0 + s0) * nx
            vy = (df1 + s1) * ny
            vz = (df2 + s2) * nz
            d2 = vx * vx + vy * vy + vz * vz
            if d2 < best_d2:
                best_d2 = d2
                target_idx = e
                sh_x = int(s0)
                sh_y = int(s1)
                sh_z = int(s2)
        if target_idx >= 0 and n_pts < max_steps + 2:
            path[n_pts, 0] = extrema_frac[target_idx, 0] + sh_x
            path[n_pts, 1] = extrema_frac[target_idx, 1] + sh_y
            path[n_pts, 2] = extrema_frac[target_idx, 2] + sh_z
            n_pts += 1

    return path, n_pts, target_idx, sh_x, sh_y, sh_z


@njit(cache=True)
def get_saddle_eigenvector(saddle_vox, data, ascend, h=0.25):
    """
    Return the unit eigenvector spanning the 1D Morse manifold at a saddle point:
      - ascend=True  (2-saddle -> maxima): largest positive eigenvalue (vecs[:, 2])
      - ascend=False (1-saddle -> minima): most negative eigenvalue (vecs[:, 0])
    """
    _, H = spline_grad_and_hess(saddle_vox, data, h)
    _, vecs = np.linalg.eigh(H)
    idx = 2 if ascend else 0
    return vecs[0, idx], vecs[1, idx], vecs[2, idx]


@njit(cache=True)
def trace_saddle_saddle_path(
    s1_coord,
    s2_coord,
    target_shift_int,
    manifold_labels,
    neighbor_transforms,
    max_nodes=80000,
):
    """
    Find a shortest periodic-image-aware voxel path from s1_coord (shift 0,0,0)
    to s2_coord + INT_TO_IMAGE[target_shift_int] along manifold_labels in
    {1, 2, 6} using a 27-bit uint32 shift bitmask per voxel.
    Returns unwrapped fractional coords (n, 3), or empty (0, 3) if unreachable.
    """
    nx, ny, nz = manifold_labels.shape
    total = nx * ny * nz
    ny_nz = ny * nz

    sx, sy, sz = int(s1_coord[0]), int(s1_coord[1]), int(s1_coord[2])
    tx, ty, tz = int(s2_coord[0]), int(s2_coord[1]), int(s2_coord[2])
    start_flat = sx * ny_nz + sy * nz + sz
    target_flat = tx * ny_nz + ty * nz + tz
    t_sh = int(target_shift_int)
    if start_flat == target_flat and t_sh == 13:
        out = np.empty((1, 3), dtype=np.float64)
        out[0, 0] = sx / float(nx)
        out[0, 1] = sy / float(ny)
        out[0, 2] = sz / float(nz)
        return out

    visited_mask = np.zeros(total, dtype=np.uint32)
    q_cap = max_nodes
    q_flat = np.empty(q_cap, dtype=np.int32)
    q_shift = np.empty(q_cap, dtype=np.uint8)
    q_parent = np.full(q_cap, -1, dtype=np.int32)
    q_dx = np.zeros(q_cap, dtype=np.int8)
    q_dy = np.zeros(q_cap, dtype=np.int8)
    q_dz = np.zeros(q_cap, dtype=np.int8)

    q_flat[0] = start_flat
    q_shift[0] = np.uint8(13)
    visited_mask[start_flat] = np.uint32(1 << 13)
    head = 0
    tail = 1
    found_node = -1

    while head < tail:
        cur_flat = q_flat[head]
        cur_s = int(q_shift[head])
        if cur_flat == target_flat and cur_s == t_sh:
            found_node = head
            break
        ci = cur_flat // ny_nz
        rem = cur_flat - ci * ny_nz
        cj = rem // nz
        ck = rem - cj * nz
        mi = INT_TO_IMAGE[cur_s, 0]
        mj = INT_TO_IMAGE[cur_s, 1]
        mk = INT_TO_IMAGE[cur_s, 2]
        for t in range(neighbor_transforms.shape[0]):
            si = neighbor_transforms[t, 0]
            sj = neighbor_transforms[t, 1]
            sk = neighbor_transforms[t, 2]
            ni, nj, nk, ssi, ssj, ssk = wrap_point_w_shift(
                ci + si, cj + sj, ck + sk, nx, ny, nz
            )
            mi1 = mi + ssi
            mj1 = mj + ssj
            mk1 = mk + ssk
            if mi1 < -1 or mi1 > 1 or mj1 < -1 or mj1 > 1 or mk1 < -1 or mk1 > 1:
                continue
            n_sh = int(IMAGE_TO_INT[mi1, mj1, mk1])
            nflat = ni * ny_nz + nj * nz + nk
            bit = np.uint32(1 << n_sh)
            if (visited_mask[nflat] & bit) != 0:
                continue
            if not (nflat == target_flat and n_sh == t_sh):
                ev = manifold_labels[ni, nj, nk]
                if ev != 1 and ev != 2 and ev != 6:
                    continue
            if tail >= q_cap:
                break
            visited_mask[nflat] |= bit
            q_flat[tail] = nflat
            q_shift[tail] = np.uint8(n_sh)
            q_parent[tail] = head
            q_dx[tail] = si
            q_dy[tail] = sj
            q_dz[tail] = sk
            tail += 1
        head += 1

    if found_node < 0:
        return np.empty((0, 3), dtype=np.float64)

    # Reconstruct path length
    length = 1
    cur = found_node
    while q_parent[cur] >= 0:
        cur = q_parent[cur]
        length += 1

    out = np.empty((length, 3), dtype=np.float64)
    rev_dx = np.empty(length - 1, dtype=np.int8)
    rev_dy = np.empty(length - 1, dtype=np.int8)
    rev_dz = np.empty(length - 1, dtype=np.int8)
    cur = found_node
    for idx in range(length - 2, -1, -1):
        rev_dx[idx] = q_dx[cur]
        rev_dy[idx] = q_dy[cur]
        rev_dz[idx] = q_dz[cur]
        cur = q_parent[cur]

    vx = float(sx)
    vy = float(sy)
    vz = float(sz)
    out[0, 0] = vx / float(nx)
    out[0, 1] = vy / float(ny)
    out[0, 2] = vz / float(nz)
    for idx in range(length - 1):
        vx += float(rev_dx[idx])
        vy += float(rev_dy[idx])
        vz += float(rev_dz[idx])
        out[idx + 1, 0] = vx / float(nx)
        out[idx + 1, 1] = vy / float(ny)
        out[idx + 1, 2] = vz / float(nz)
    return out
