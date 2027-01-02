# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.voronoi import get_plane_dist


@njit(cache=True)
def _build_plane_groups(site_indices, site_transforms):
    n_planes = len(site_indices)
    if n_planes == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=site_indices.dtype),
        )
    # Count groups
    n_groups = 1
    prev_s = site_indices[0]
    prev_t = site_transforms[0]
    for p in range(1, n_planes):
        if site_indices[p] != prev_s or site_transforms[p] != prev_t:
            n_groups += 1
            prev_s = site_indices[p]
            prev_t = site_transforms[p]

    group_starts = np.empty(n_groups, dtype=np.int64)
    group_ends = np.empty(n_groups, dtype=np.int64)
    group_sites = np.empty(n_groups, dtype=site_indices.dtype)

    g = 0
    group_starts[0] = 0
    prev_s = site_indices[0]
    prev_t = site_transforms[0]
    group_sites[0] = prev_s
    for p in range(1, n_planes):
        if site_indices[p] != prev_s or site_transforms[p] != prev_t:
            group_ends[g] = p
            g += 1
            group_starts[g] = p
            prev_s = site_indices[p]
            prev_t = site_transforms[p]
            group_sites[g] = prev_s
    group_ends[g] = n_planes
    return group_starts, group_ends, group_sites


@njit(parallel=True, cache=True)
def _collect_unassigned(labels, exclude_mask, max_val):
    nx, ny, nz = labels.shape
    row_counts = np.zeros(nx, dtype=np.int64)
    for i in prange(nx):
        c = 0
        for j in range(ny):
            for k in range(nz):
                if labels[i, j, k] == max_val and not exclude_mask[i, j, k]:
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
                if labels[i, j, k] == max_val and not exclude_mask[i, j, k]:
                    coords[pos, 0] = i
                    coords[pos, 1] = j
                    coords[pos, 2] = k
                    pos += 1
    return coords


@njit(parallel=True, cache=True)
def get_in_partition_assignments(
    data: NDArray,
    labels: NDArray,
    site_indices: NDArray,
    site_transforms: NDArray,
    plane_equations: NDArray,
    exclude_mask: NDArray,
    min_plane_dist: float,
    max_val: int,
    lattice_matrix: NDArray,
):
    nx, ny, nz = data.shape

    g00 = lattice_matrix[0, 0] / nx
    g01 = lattice_matrix[0, 1] / nx
    g02 = lattice_matrix[0, 2] / nx
    g10 = lattice_matrix[1, 0] / ny
    g11 = lattice_matrix[1, 1] / ny
    g12 = lattice_matrix[1, 2] / ny
    g20 = lattice_matrix[2, 0] / nz
    g21 = lattice_matrix[2, 1] / nz
    g22 = lattice_matrix[2, 2] / nz

    group_starts, group_ends, group_sites = _build_plane_groups(
        site_indices, site_transforms
    )
    n_groups = group_starts.size
    neg_min_dist = -min_plane_dist

    slice_charges = np.zeros((nx, max_val), dtype=np.float64)
    slice_volumes = np.zeros((nx, max_val), dtype=np.int64)

    for i in prange(nx):
        xi = i * g00
        yi = i * g01
        zi = i * g02
        for j in range(ny):
            xij = xi + j * g10
            yij = yi + j * g11
            zij = zi + j * g12
            for k in range(nz):
                if exclude_mask[i, j, k]:
                    lbl = labels[i, j, k]
                    if lbl < max_val:
                        slice_charges[i, lbl] += data[i, j, k]
                        slice_volumes[i, lbl] += 1
                    continue

                ci = xij + k * g20
                cj = yij + k * g21
                ck = zij + k * g22
                assigned_site = -1
                for g in range(n_groups):
                    start = group_starts[g]
                    end = group_ends[g]
                    inside = True
                    for p in range(start, end):
                        if (
                            get_plane_dist((ci, cj, ck), plane_equations[p])
                            > neg_min_dist
                        ):
                            inside = False
                            break
                    if inside:
                        assigned_site = group_sites[g]
                        break

                if assigned_site >= 0:
                    labels[i, j, k] = assigned_site
                    slice_charges[i, assigned_site] += data[i, j, k]
                    slice_volumes[i, assigned_site] += 1
                else:
                    lbl = labels[i, j, k]
                    if lbl < max_val:
                        slice_charges[i, lbl] += data[i, j, k]
                        slice_volumes[i, lbl] += 1

    charges = np.zeros(max_val, dtype=np.float64)
    volumes = np.zeros(max_val, dtype=np.float64)
    for i in range(nx):
        for s in range(max_val):
            charges[s] += slice_charges[i, s]
            volumes[s] += float(slice_volumes[i, s])
    return labels, charges, volumes


@njit(parallel=True, cache=True)
def get_outside_partition_assignments(
    data,
    labels,
    exclude_mask,
    sphere_transforms,
    transform_dists,
    transform_breaks,
    charges,
    volumes,
    max_val,
):
    nx, ny, nz = data.shape
    unassigned_indices = _collect_unassigned(labels, exclude_mask, max_val)
    num_unassigned = unassigned_indices.shape[0]
    if num_unassigned == 0:
        return labels, charges, volumes

    max_fracs = 10
    site_assignments = np.empty((num_unassigned, max_fracs), dtype=np.uint32)
    site_fractions = np.zeros((num_unassigned, max_fracs), dtype=np.float64)

    n_trans = sphere_transforms.shape[0]
    n_breaks = len(transform_breaks)

    for point_idx in prange(num_unassigned):
        i = unassigned_indices[point_idx, 0]
        j = unassigned_indices[point_idx, 1]
        k = unassigned_indices[point_idx, 2]
        # Small local touched-site arrays avoid allocating np.zeros(max_val) per voxel
        local_sites = np.empty(16, dtype=np.int64)
        local_counts = np.empty(16, dtype=np.float64)
        local_cap = 16
        n_found = 0
        total_counts = 0.0
        break_idx = 0
        current_break = transform_breaks[0]
        found = False

        for trans_idx in range(n_trans):
            si = sphere_transforms[trans_idx, 0]
            sj = sphere_transforms[trans_idx, 1]
            sk = sphere_transforms[trans_idx, 2]
            ni = (i + si) % nx
            nj = (j + sj) % ny
            nk = (k + sk) % nz
            label = labels[ni, nj, nk]

            if label < max_val:
                found = True
                portion = 1.0 / transform_dists[trans_idx]
                total_counts += portion
                pos = -1
                for p in range(n_found):
                    if local_sites[p] == label:
                        pos = p
                        break
                if pos >= 0:
                    local_counts[pos] += portion
                else:
                    if n_found == local_cap:
                        new_cap = local_cap * 2
                        ns = np.empty(new_cap, dtype=np.int64)
                        nc = np.empty(new_cap, dtype=np.float64)
                        for p in range(n_found):
                            ns[p] = local_sites[p]
                            nc[p] = local_counts[p]
                        local_sites = ns
                        local_counts = nc
                        local_cap = new_cap
                    local_sites[n_found] = label
                    local_counts[n_found] = portion
                    n_found += 1

            if trans_idx == current_break and found:
                if n_found > max_fracs:
                    order = np.argsort(local_counts[:n_found])[-max_fracs:][::-1]
                    new_total = 0.0
                    for idx in range(max_fracs):
                        new_total += local_counts[order[idx]]
                    inv_total = 1.0 / new_total
                    for idx in range(max_fracs):
                        o = order[idx]
                        site_assignments[point_idx, idx] = local_sites[o]
                        site_fractions[point_idx, idx] = local_counts[o] * inv_total
                else:
                    inv_total = 1.0 / total_counts
                    for idx in range(n_found):
                        site_assignments[point_idx, idx] = local_sites[idx]
                        site_fractions[point_idx, idx] = local_counts[idx] * inv_total
                break
            elif trans_idx == current_break:
                break_idx += 1
                if break_idx == n_breaks:
                    break
                current_break = transform_breaks[break_idx]

    tie_indices = []
    tie_charges = []
    tol = 1e-6
    approx_charges = charges.copy()
    for point_idx in range(num_unassigned):
        i = unassigned_indices[point_idx, 0]
        j = unassigned_indices[point_idx, 1]
        k = unassigned_indices[point_idx, 2]
        charge = data[i, j, k]
        sites = site_assignments[point_idx]
        fracs = site_fractions[point_idx]

        best_frac = 0.0
        best_site = -1
        tie = False
        for m in range(max_fracs):
            frac = fracs[m]
            if frac == 0.0:
                break
            site = sites[m]
            if frac > best_frac + tol:
                best_frac = frac
                best_site = site
                tie = False
            elif frac > best_frac - tol:
                tie = True

        if not tie:
            labels[i, j, k] = best_site
            approx_charges[best_site] += charge
            for m in range(max_fracs):
                frac = fracs[m]
                if frac == 0.0:
                    break
                site = sites[m]
                charges[site] += charge * frac
                volumes[site] += frac
        else:
            tie_indices.append(point_idx)
            tie_charges.append(charge)

    sorted_indices = np.flip(np.argsort(np.array(tie_charges)))
    for sorted_idx in sorted_indices:
        charge = tie_charges[sorted_idx]
        point_idx = tie_indices[sorted_idx]
        i = unassigned_indices[point_idx, 0]
        j = unassigned_indices[point_idx, 1]
        k = unassigned_indices[point_idx, 2]
        sites = site_assignments[point_idx]
        fracs = site_fractions[point_idx]
        for m in range(max_fracs):
            frac = fracs[m]
            if frac == 0.0:
                break
            site = sites[m]
            charges[site] += charge * frac
            volumes[site] += frac

        best_frac = 0.0
        for m in range(max_fracs):
            frac = fracs[m]
            if frac == 0.0:
                break
            if frac > best_frac:
                best_frac = frac

        best_improvement = -1.0
        best_site = -1
        for m in range(max_fracs):
            frac = fracs[m]
            if frac == 0.0:
                break
            if frac < best_frac - tol:
                continue
            site = sites[m]
            diff = approx_charges[site] - charges[site]
            before = abs(diff)
            after = abs(diff + charge)
            improvement = (before - after) / charges[site]
            if improvement > best_improvement:
                best_improvement = improvement
                best_site = site
        labels[i, j, k] = best_site
        approx_charges[best_site] += charge

    return labels, charges, volumes


@njit(cache=True)
def get_badelf_assignments(
    data: NDArray,
    labels: NDArray,
    site_indices: NDArray,
    site_transforms: NDArray,
    plane_equations: NDArray,
    exclude_mask: NDArray,
    min_plane_dist: float,
    lattice_matrix: NDArray,
    sphere_transforms,
    transform_dists,
    transform_breaks,
    max_val,
):
    labels, charges, volumes = get_in_partition_assignments(
        data=data,
        labels=labels,
        site_indices=site_indices,
        site_transforms=site_transforms,
        plane_equations=plane_equations,
        exclude_mask=exclude_mask,
        min_plane_dist=min_plane_dist,
        max_val=max_val,
        lattice_matrix=lattice_matrix,
    )

    labels, charges, volumes = get_outside_partition_assignments(
        data,
        labels,
        exclude_mask,
        sphere_transforms,
        transform_dists,
        transform_breaks,
        charges,
        volumes,
        max_val=max_val,
    )

    return labels, charges, volumes


@njit(cache=True)
def get_elf_dimensionality_numba(
    elf_data,
    nna_mask,
    feature_indices,
    cutoff: float,
) -> int:
    """
    Bounded (2, 2, 2) periodic 26-connected BFS seeded only from active NNA
    feature points, avoiding allocating np.tile(mask, [2, 2, 2]) or running
    scipy.ndimage.label on an 8x supercell.
    """
    nx, ny, nz = elf_data.shape
    sx, sy, sz = nx * 2, ny * 2, nz * 2
    sy_sz = sy * sz

    # Collect active seed coordinates (modulo grid shape)
    n_feat = feature_indices.shape[0]
    active_seeds = np.empty((n_feat, 3), dtype=np.int32)
    n_active = 0
    for f in range(n_feat):
        fx = feature_indices[f, 0]
        fy = feature_indices[f, 1]
        fz = feature_indices[f, 2]
        if nna_mask[fx, fy, fz] and elf_data[fx, fy, fz] >= cutoff:
            active_seeds[n_active, 0] = fx
            active_seeds[n_active, 1] = fy
            active_seeds[n_active, 2] = fz
            n_active += 1

    if n_active == 0:
        return 0

    # 8 periodic copies inside the 2x2x2 supercell
    shifts = (
        (0, 0, 0),
        (nx, 0, 0),
        (0, ny, 0),
        (0, 0, nz),
        (nx, ny, 0),
        (nx, 0, nz),
        (0, ny, nz),
        (nx, ny, nz),
    )
    # 13 symmetric directions across the 8 copies
    conn_a = (0, 0, 0, 0, 0, 0, 3, 3, 1, 0, 1, 2, 3)
    conn_b = (1, 2, 3, 4, 5, 6, 1, 2, 2, 7, 6, 5, 4)

    # Track component labels lazily only for visited supercell voxels
    # Use int32 array (1/2 size of int64, 0 = unvisited)
    comp = np.zeros((sx, sy, sz), dtype=np.int32)
    # Worst-case queue size: number of active voxels in 1x cell * 8
    max_q = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if nna_mask[i, j, k] and elf_data[i, j, k] >= cutoff:
                    max_q += 1
    if max_q == 0:
        return 0
    queue = np.empty(max_q * 8, dtype=np.int64)

    next_label = 1
    for f in range(n_active):
        fx = active_seeds[f, 0]
        fy = active_seeds[f, 1]
        fz = active_seeds[f, 2]
        for s_idx in range(8):
            ox = fx + shifts[s_idx][0]
            oy = fy + shifts[s_idx][1]
            oz = fz + shifts[s_idx][2]
            if comp[ox, oy, oz] != 0:
                continue
            comp[ox, oy, oz] = next_label
            head = 0
            tail = 1
            queue[0] = ox * sy_sz + oy * sz + oz
            while head < tail:
                flat = queue[head]
                head += 1
                cx = flat // sy_sz
                rem = flat - cx * sy_sz
                cy = rem // sz
                cz = rem - cy * sz
                x0 = cx - 1 if cx > 0 else 0
                x1 = cx + 1 if cx + 1 < sx else sx - 1
                y0 = cy - 1 if cy > 0 else 0
                y1 = cy + 1 if cy + 1 < sy else sy - 1
                z0 = cz - 1 if cz > 0 else 0
                z1 = cz + 1 if cz + 1 < sz else sz - 1
                for ni in range(x0, x1 + 1):
                    mi = ni if ni < nx else ni - nx
                    for nj in range(y0, y1 + 1):
                        mj = nj if nj < ny else nj - ny
                        for nk in range(z0, z1 + 1):
                            if comp[ni, nj, nk] != 0:
                                continue
                            mk = nk if nk < nz else nk - nz
                            if nna_mask[mi, mj, mk] and elf_data[mi, mj, mk] >= cutoff:
                                comp[ni, nj, nk] = next_label
                                queue[tail] = ni * sy_sz + nj * sz + nk
                                tail += 1
            next_label += 1

    max_dim = 0
    for f in range(n_active):
        fx = active_seeds[f, 0]
        fy = active_seeds[f, 1]
        fz = active_seeds[f, 2]
        connections_num = 0
        for c_idx in range(13):
            a = conn_a[c_idx]
            b = conn_b[c_idx]
            la = comp[fx + shifts[a][0], fy + shifts[a][1], fz + shifts[a][2]]
            lb = comp[fx + shifts[b][0], fy + shifts[b][1], fz + shifts[b][2]]
            if la == lb:
                connections_num += 1
        if connections_num == 0:
            d = 0
        elif connections_num == 1:
            d = 1
        elif 1 < connections_num <= 4:
            d = 2
        elif 5 < connections_num <= 13:
            d = 3
        else:
            d = 2
        if d > max_dim:
            max_dim = d

    return max_dim
