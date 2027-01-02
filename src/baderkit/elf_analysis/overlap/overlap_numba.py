# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange

from baderkit.global_numba.transforms import IMAGE_TO_INT, INT_TO_IMAGE

_MAX_DENSE_LUT = 16_000_000


@njit(parallel=True, cache=True)
def _get_unique_overlaps_dense(
    atom_labels,
    local_labels,
    atom_images,
    local_images,
    num_atoms,
    num_local,
):
    nx, ny, nz = atom_labels.shape
    stride_atom = num_local * 27
    present = np.zeros(num_atoms * stride_atom, dtype=np.bool_)

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                al = atom_labels[i, j, k]
                ll = local_labels[i, j, k]
                if al >= num_atoms or ll >= num_local:
                    continue
                ai = atom_images[i, j, k]
                li = local_images[i, j, k]
                mi = INT_TO_IMAGE[li, 0] - INT_TO_IMAGE[ai, 0]
                mj = INT_TO_IMAGE[li, 1] - INT_TO_IMAGE[ai, 1]
                mk = INT_TO_IMAGE[li, 2] - INT_TO_IMAGE[ai, 2]
                pair_img = IMAGE_TO_INT[mi, mj, mk]
                present[al * stride_atom + ll * 27 + pair_img] = True

    count = 0
    n_keys = present.size
    for idx in range(n_keys):
        if present[idx]:
            count += 1

    out = np.empty((count, 3), dtype=np.int64)
    pos = 0
    for idx in range(n_keys):
        if present[idx]:
            al = idx // stride_atom
            rem = idx - al * stride_atom
            ll = rem // 27
            img = rem - ll * 27
            out[pos, 0] = al
            out[pos, 1] = ll
            out[pos, 2] = img
            pos += 1
    return out


@njit(cache=True)
def _get_unique_overlaps_sparse(
    atom_labels,
    local_labels,
    atom_images,
    local_images,
    num_atoms,
    num_local,
):
    nx, ny, nz = atom_labels.shape
    stride_atom = np.int64(num_local) * np.int64(27)
    pairs = set()

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                al = atom_labels[i, j, k]
                ll = local_labels[i, j, k]
                if al >= num_atoms or ll >= num_local:
                    continue
                ai = atom_images[i, j, k]
                li = local_images[i, j, k]
                mi = INT_TO_IMAGE[li, 0] - INT_TO_IMAGE[ai, 0]
                mj = INT_TO_IMAGE[li, 1] - INT_TO_IMAGE[ai, 1]
                mk = INT_TO_IMAGE[li, 2] - INT_TO_IMAGE[ai, 2]
                pair_img = IMAGE_TO_INT[mi, mj, mk]
                key = (
                    np.int64(al) * stride_atom + np.int64(ll) * 27 + np.int64(pair_img)
                )
                pairs.add(key)

    n_pairs = len(pairs)
    keys = np.empty(n_pairs, dtype=np.int64)
    pos = 0
    for key in pairs:
        keys[pos] = key
        pos += 1
    keys.sort()

    out = np.empty((n_pairs, 3), dtype=np.int64)
    for pos in range(n_pairs):
        key = keys[pos]
        al = key // stride_atom
        rem = key - al * stride_atom
        ll = rem // 27
        img = rem - ll * 27
        out[pos, 0] = al
        out[pos, 1] = ll
        out[pos, 2] = img
    return out


def get_overlap_table(
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    num_atoms,
    num_local,
):
    if int(num_atoms) * int(num_local) * 27 <= _MAX_DENSE_LUT:
        return _get_unique_overlaps_dense(
            atom_labels,
            local_labels,
            atom_images,
            local_images,
            num_atoms,
            num_local,
        )
    return _get_unique_overlaps_sparse(
        atom_labels,
        local_labels,
        atom_images,
        local_images,
        num_atoms,
        num_local,
    )


@njit(parallel=True, cache=True)
def _get_overlap_cv_dense(
    unique_overlaps,
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    charge_data,
    cell_volume,
    num_atoms,
    num_local,
):
    nx, ny, nz = local_labels.shape
    n_overlaps = unique_overlaps.shape[0]
    stride_atom = num_local * 27
    lut = np.full(num_atoms * stride_atom, -1, dtype=np.int32)
    for idx in range(n_overlaps):
        al = unique_overlaps[idx, 0]
        ll = unique_overlaps[idx, 1]
        img = unique_overlaps[idx, 2]
        lut[al * stride_atom + ll * 27 + img] = idx

    slice_charges = np.zeros((nx, n_overlaps), dtype=np.float64)
    slice_volumes = np.zeros((nx, n_overlaps), dtype=np.int64)

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                al = atom_labels[i, j, k]
                ll = local_labels[i, j, k]
                if al >= num_atoms or ll >= num_local:
                    continue
                ai = atom_images[i, j, k]
                li = local_images[i, j, k]
                mi = INT_TO_IMAGE[li, 0] - INT_TO_IMAGE[ai, 0]
                mj = INT_TO_IMAGE[li, 1] - INT_TO_IMAGE[ai, 1]
                mk = INT_TO_IMAGE[li, 2] - INT_TO_IMAGE[ai, 2]
                pair_img = IMAGE_TO_INT[mi, mj, mk]
                oi = lut[al * stride_atom + ll * 27 + pair_img]
                if oi >= 0:
                    slice_charges[i, oi] += charge_data[i, j, k]
                    slice_volumes[i, oi] += 1

    pair_charges = np.zeros(n_overlaps, dtype=np.float64)
    pair_vol_int = np.zeros(n_overlaps, dtype=np.int64)
    for i in range(nx):
        for oi in range(n_overlaps):
            pair_charges[oi] += slice_charges[i, oi]
            pair_vol_int[oi] += slice_volumes[i, oi]

    pair_charges /= nx * ny * nz
    pair_volumes = pair_vol_int.astype(np.float64)
    pair_volumes = cell_volume * (pair_volumes / pair_volumes.sum())
    return pair_charges, pair_volumes


@njit(parallel=True, cache=True)
def _get_overlap_cv_sparse(
    sorted_keys,
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    charge_data,
    cell_volume,
    num_atoms,
    num_local,
):
    nx, ny, nz = local_labels.shape
    n_overlaps = sorted_keys.size
    stride_atom = np.int64(num_local) * np.int64(27)
    slice_charges = np.zeros((nx, n_overlaps), dtype=np.float64)
    slice_volumes = np.zeros((nx, n_overlaps), dtype=np.int64)

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                al = atom_labels[i, j, k]
                ll = local_labels[i, j, k]
                if al >= num_atoms or ll >= num_local:
                    continue
                ai = atom_images[i, j, k]
                li = local_images[i, j, k]
                mi = INT_TO_IMAGE[li, 0] - INT_TO_IMAGE[ai, 0]
                mj = INT_TO_IMAGE[li, 1] - INT_TO_IMAGE[ai, 1]
                mk = INT_TO_IMAGE[li, 2] - INT_TO_IMAGE[ai, 2]
                pair_img = IMAGE_TO_INT[mi, mj, mk]
                key = (
                    np.int64(al) * stride_atom + np.int64(ll) * 27 + np.int64(pair_img)
                )
                lo = 0
                hi = n_overlaps - 1
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    kv = sorted_keys[mid]
                    if kv < key:
                        lo = mid + 1
                    elif kv > key:
                        hi = mid - 1
                    else:
                        slice_charges[i, mid] += charge_data[i, j, k]
                        slice_volumes[i, mid] += 1
                        break

    pair_charges = np.zeros(n_overlaps, dtype=np.float64)
    pair_vol_int = np.zeros(n_overlaps, dtype=np.int64)
    for i in range(nx):
        for oi in range(n_overlaps):
            pair_charges[oi] += slice_charges[i, oi]
            pair_vol_int[oi] += slice_volumes[i, oi]

    pair_charges /= nx * ny * nz
    pair_volumes = pair_vol_int.astype(np.float64)
    pair_volumes = cell_volume * (pair_volumes / pair_volumes.sum())
    return pair_charges, pair_volumes


def get_overlap_charge_volume(
    unique_overlaps,
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    charge_data,
    cell_volume,
    num_atoms=None,
    num_local=None,
):
    if num_atoms is None:
        num_atoms = int(unique_overlaps[:, 0].max()) + 1 if len(unique_overlaps) else 0
    if num_local is None:
        num_local = int(unique_overlaps[:, 1].max()) + 1 if len(unique_overlaps) else 0
    if num_atoms == 0 or num_local == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if int(num_atoms) * int(num_local) * 27 <= _MAX_DENSE_LUT:
        return _get_overlap_cv_dense(
            unique_overlaps,
            atom_labels,
            atom_images,
            local_labels,
            local_images,
            charge_data,
            cell_volume,
            num_atoms,
            num_local,
        )
    stride_atom = np.int64(num_local) * np.int64(27)
    keys = (
        unique_overlaps[:, 0].astype(np.int64) * stride_atom
        + unique_overlaps[:, 1].astype(np.int64) * 27
        + unique_overlaps[:, 2].astype(np.int64)
    )
    if keys.size > 1 and not np.all(keys[:-1] <= keys[1:]):
        order = np.argsort(keys)
        pair_charges, pair_volumes = _get_overlap_cv_sparse(
            keys[order],
            atom_labels,
            atom_images,
            local_labels,
            local_images,
            charge_data,
            cell_volume,
            num_atoms,
            num_local,
        )
        out_charges = np.empty_like(pair_charges)
        out_volumes = np.empty_like(pair_volumes)
        out_charges[order] = pair_charges
        out_volumes[order] = pair_volumes
        return out_charges, out_volumes
    return _get_overlap_cv_sparse(
        keys,
        atom_labels,
        atom_images,
        local_labels,
        local_images,
        charge_data,
        cell_volume,
        num_atoms,
        num_local,
    )


@njit(parallel=True, cache=True)
def _get_overlap_labels_dense(
    unique_overlaps,
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    out,
    num_atoms,
    num_local,
):
    nx, ny, nz = local_labels.shape
    n_overlaps = unique_overlaps.shape[0]
    stride_atom = num_local * 27
    lut = np.full(num_atoms * stride_atom, n_overlaps, dtype=np.int64)
    for idx in range(n_overlaps):
        al = unique_overlaps[idx, 0]
        ll = unique_overlaps[idx, 1]
        img = unique_overlaps[idx, 2]
        lut[al * stride_atom + ll * 27 + img] = idx

    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                al = atom_labels[i, j, k]
                ll = local_labels[i, j, k]
                if al >= num_atoms or ll >= num_local:
                    out[i, j, k] = n_overlaps
                    continue
                ai = atom_images[i, j, k]
                li = local_images[i, j, k]
                mi = INT_TO_IMAGE[li, 0] - INT_TO_IMAGE[ai, 0]
                mj = INT_TO_IMAGE[li, 1] - INT_TO_IMAGE[ai, 1]
                mk = INT_TO_IMAGE[li, 2] - INT_TO_IMAGE[ai, 2]
                pair_img = IMAGE_TO_INT[mi, mj, mk]
                out[i, j, k] = lut[al * stride_atom + ll * 27 + pair_img]


@njit(parallel=True, cache=True)
def _get_overlap_labels_sparse(
    sorted_keys,
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    out,
    num_atoms,
    num_local,
):
    nx, ny, nz = local_labels.shape
    n_overlaps = sorted_keys.size
    stride_atom = np.int64(num_local) * np.int64(27)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                al = atom_labels[i, j, k]
                ll = local_labels[i, j, k]
                if al >= num_atoms or ll >= num_local:
                    out[i, j, k] = n_overlaps
                    continue
                ai = atom_images[i, j, k]
                li = local_images[i, j, k]
                mi = INT_TO_IMAGE[li, 0] - INT_TO_IMAGE[ai, 0]
                mj = INT_TO_IMAGE[li, 1] - INT_TO_IMAGE[ai, 1]
                mk = INT_TO_IMAGE[li, 2] - INT_TO_IMAGE[ai, 2]
                pair_img = IMAGE_TO_INT[mi, mj, mk]
                key = (
                    np.int64(al) * stride_atom + np.int64(ll) * 27 + np.int64(pair_img)
                )
                lo = 0
                hi = n_overlaps - 1
                found = n_overlaps
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    kv = sorted_keys[mid]
                    if kv < key:
                        lo = mid + 1
                    elif kv > key:
                        hi = mid - 1
                    else:
                        found = mid
                        break
                out[i, j, k] = found


def get_overlap_labels(
    unique_overlaps,
    atom_labels,
    atom_images,
    local_labels,
    local_images,
    num_atoms,
    num_local,
    dtype,
):
    out = np.empty(local_labels.shape, dtype=dtype)
    if num_atoms == 0 or num_local == 0 or len(unique_overlaps) == 0:
        out.fill(len(unique_overlaps))
        return out
    if int(num_atoms) * int(num_local) * 27 <= _MAX_DENSE_LUT:
        _get_overlap_labels_dense(
            unique_overlaps,
            atom_labels,
            atom_images,
            local_labels,
            local_images,
            out,
            num_atoms,
            num_local,
        )
    else:
        stride_atom = np.int64(num_local) * np.int64(27)
        keys = (
            unique_overlaps[:, 0].astype(np.int64) * stride_atom
            + unique_overlaps[:, 1].astype(np.int64) * 27
            + unique_overlaps[:, 2].astype(np.int64)
        )
        if keys.size > 1 and not np.all(keys[:-1] <= keys[1:]):
            order = np.argsort(keys)
            _get_overlap_labels_sparse(
                keys[order],
                atom_labels,
                atom_images,
                local_labels,
                local_images,
                out,
                num_atoms,
                num_local,
            )
            n_keys = len(order)
            remap = np.empty(n_keys + 1, dtype=dtype)
            remap[:n_keys] = order
            remap[n_keys] = n_keys
            return remap[out]
        _get_overlap_labels_sparse(
            keys,
            atom_labels,
            atom_images,
            local_labels,
            local_images,
            out,
            num_atoms,
            num_local,
        )
    return out


@njit(cache=True)
def get_basin_fractions(
    overlap_table,
    overlap_charges,
    overlap_volumes,
    num_basins,
    tol,
):
    # Pre-group overlap rows by local basin index (column 1) in O(N_overlaps) CSR
    n_rows = overlap_table.shape[0]
    counts = np.zeros(num_basins, dtype=np.int64)
    for r in range(n_rows):
        counts[overlap_table[r, 1]] += 1
    offsets = np.zeros(num_basins + 1, dtype=np.int64)
    for b in range(num_basins):
        offsets[b + 1] = offsets[b] + counts[b]
    cursor = offsets[:-1].copy()
    grouped_rows = np.empty(n_rows, dtype=np.int64)
    for r in range(n_rows):
        b = overlap_table[r, 1]
        grouped_rows[cursor[b]] = r
        cursor[b] += 1

    basin_charge_frac = []
    basin_volume_frac = []
    for idx in range(num_basins):
        start = offsets[idx]
        end = offsets[idx + 1]
        m = end - start
        if m == 0:
            basin_charge_frac.append(np.empty((0, 3), dtype=np.float64))
            basin_volume_frac.append(np.empty((0, 3), dtype=np.float64))
            continue

        # Each (atom_label, basin_image) pair is already unique per local basin
        # because unique_overlaps is deduplicated by (atom_label, local_label, image).
        neigh_pairs = np.empty((m, 2), dtype=np.int64)
        charge_counts = np.empty(m, dtype=np.float64)
        volume_counts = np.empty(m, dtype=np.float64)
        total_q = 0.0
        total_v = 0.0
        for p in range(m):
            r = grouped_rows[start + p]
            al = overlap_table[r, 0]
            bi = overlap_table[r, 2]
            mi = -INT_TO_IMAGE[bi, 0]
            mj = -INT_TO_IMAGE[bi, 1]
            mk = -INT_TO_IMAGE[bi, 2]
            neigh_pairs[p, 0] = al
            neigh_pairs[p, 1] = IMAGE_TO_INT[mi, mj, mk]
            qv = overlap_charges[r]
            vv = overlap_volumes[r]
            charge_counts[p] = qv
            volume_counts[p] = vv
            total_q += qv
            total_v += vv

        charge_fracs = charge_counts / total_q
        volume_fracs = volume_counts / total_v
        q_max = charge_fracs.max()
        v_max = volume_fracs.max()

        keep_count = 0
        for p in range(m):
            if (charge_fracs[p] / q_max > tol) and (volume_fracs[p] / v_max > tol):
                keep_count += 1
        kept_pairs = np.empty((keep_count, 2), dtype=np.int64)
        kept_q = np.empty(keep_count, dtype=np.float64)
        kept_v = np.empty(keep_count, dtype=np.float64)
        pos = 0
        sum_q = 0.0
        sum_v = 0.0
        for p in range(m):
            if (charge_fracs[p] / q_max > tol) and (volume_fracs[p] / v_max > tol):
                kept_pairs[pos, 0] = neigh_pairs[p, 0]
                kept_pairs[pos, 1] = neigh_pairs[p, 1]
                kept_q[pos] = charge_fracs[p]
                kept_v[pos] = volume_fracs[p]
                sum_q += charge_fracs[p]
                sum_v += volume_fracs[p]
                pos += 1

        q_order = np.argsort(kept_q)[::-1]
        q_out = np.empty((keep_count, 3), dtype=np.float64)
        for p in range(keep_count):
            si = q_order[p]
            q_out[p, 0] = kept_pairs[si, 0]
            q_out[p, 1] = kept_pairs[si, 1]
            q_out[p, 2] = kept_q[si] / sum_q
        basin_charge_frac.append(q_out)

        v_order = np.argsort(kept_v)[::-1]
        v_out = np.empty((keep_count, 3), dtype=np.float64)
        for p in range(keep_count):
            si = v_order[p]
            v_out[p, 0] = kept_pairs[si, 0]
            v_out[p, 1] = kept_pairs[si, 1]
            v_out[p, 2] = kept_v[si] / sum_v
        basin_volume_frac.append(v_out)

    return basin_charge_frac, basin_volume_frac


@njit(cache=True)
def _build_qtaim_groups_single_pass(local_fractions, num_atoms, abs_tol):
    # Single counting pass + single fill pass: O(total_entries) instead of O(N_atoms * total_entries)
    counts = np.zeros(num_atoms, dtype=np.int64)
    n_local = len(local_fractions)
    for local_idx in range(n_local):
        fracs = local_fractions[local_idx]
        for r in range(fracs.shape[0]):
            if fracs[r, 2] >= abs_tol:
                counts[int(fracs[r, 0])] += 1

    out = []
    for a in range(num_atoms):
        out.append(np.empty((counts[a], 3), dtype=np.float64))

    cursors = np.zeros(num_atoms, dtype=np.int64)
    for local_idx in range(n_local):
        fracs = local_fractions[local_idx]
        for r in range(fracs.shape[0]):
            frac = fracs[r, 2]
            if frac < abs_tol:
                continue
            atom_idx = int(fracs[r, 0])
            atom_image = int(fracs[r, 1])
            mi = -INT_TO_IMAGE[atom_image, 0]
            mj = -INT_TO_IMAGE[atom_image, 1]
            mk = -INT_TO_IMAGE[atom_image, 2]
            image = IMAGE_TO_INT[mi, mj, mk]
            pos = cursors[atom_idx]
            out[atom_idx][pos, 0] = float(local_idx)
            out[atom_idx][pos, 1] = float(image)
            out[atom_idx][pos, 2] = frac
            cursors[atom_idx] = pos + 1
    return out


def get_qtaim_groups(
    local_charge_fractions,
    local_volume_fractions,
    num_atoms,
    abs_tol=0.01,
):
    atom_frac = _build_qtaim_groups_single_pass(
        local_charge_fractions, num_atoms, abs_tol
    )
    atom_vol_frac = _build_qtaim_groups_single_pass(
        local_volume_fractions, num_atoms, abs_tol
    )
    return atom_frac, atom_vol_frac


def get_overlap_fractions(
    overlap_table,
    overlap_charges,
    overlap_volumes,
    num_local,
    num_atoms,
    basin_tol,
    atom_tol,
):
    local_charge_frac, local_volume_frac = get_basin_fractions(
        overlap_table,
        overlap_charges,
        overlap_volumes,
        num_basins=num_local,
        tol=basin_tol,
    )
    atom_charge_frac, atom_volume_frac = get_qtaim_groups(
        local_charge_fractions=local_charge_frac,
        local_volume_fractions=local_volume_frac,
        num_atoms=num_atoms,
        abs_tol=atom_tol,
    )
    return local_charge_frac, local_volume_frac, atom_charge_frac, atom_volume_frac


@njit(cache=True)
def get_atom_shell_groups(
    atom_local_groups,
    atom_frac_coords,
    local_frac_coords,
    local_center_frac_coords,
    matrix,
    voxel_dist,
    tol=0.2,
):
    coord_groups = []
    basin_dists = []
    for atom_idx in range(len(atom_frac_coords)):
        atom_frac = atom_frac_coords[atom_idx]
        atom_cart = atom_frac @ matrix
        local_group = atom_local_groups[atom_idx]
        if len(local_group) == 0:
            coord_groups.append([np.empty((0), dtype=np.int64)])
            basin_dists.append([0.0][1:])
            continue

        neigh_dists = np.zeros(len(local_group), dtype=np.float64)
        for local_idx, (label, image, _) in enumerate(local_group):
            image1 = INT_TO_IMAGE[int(image)]
            local_frac = local_frac_coords[int(label)]
            center_frac = local_center_frac_coords[int(label)]
            comparison_frac = center_frac - np.round(center_frac - local_frac) + image1
            local_cart = comparison_frac @ matrix
            offset = local_cart - atom_cart
            neigh_dists[local_idx] = np.linalg.norm(offset)

        neigh_indices = np.argsort(neigh_dists)
        groups = []
        average_dists = []
        current_val = neigh_dists[neigh_indices[0]]
        current_group = [neigh_indices[0]]
        for idx in neigh_indices[1:]:
            dist = neigh_dists[idx]
            if dist <= 1e-12:
                current_group.append(idx)
                continue
            vox_diff = voxel_dist / dist
            rel_diff = (dist - current_val) / dist
            in_shell = rel_diff < tol or rel_diff < vox_diff
            current_val = dist
            if dist > 1e-12 and in_shell:
                current_group.append(idx)
            else:
                group_array = np.array(current_group, dtype=np.int64)
                group_dists = neigh_dists[group_array]
                groups.append(group_array)
                average_dists.append(np.average(group_dists))
                current_group = [idx]
        current_group = np.array(current_group, dtype=np.int64)
        groups.append(current_group)
        group_dists = neigh_dists[current_group]
        average_dists.append(np.average(group_dists))

        coord_groups.append(groups)
        basin_dists.append(average_dists)

    return coord_groups, basin_dists


@njit(parallel=True, cache=True)
def get_atom_charge_claims(
    access_sets,
    bond_fractions,
    local_basin_charges,
    equiv_species,
    num_atoms,
    num_local,
):
    unique_species = np.unique(equiv_species)
    charge_claims = []
    for _ in range(num_atoms):
        charge_claims.append(np.empty((0, 0), dtype=np.float64))

    access_numbers = np.empty(num_atoms, dtype=np.float64)
    species_nums = np.empty(num_atoms, dtype=np.float64)
    connection_indices = np.empty(num_atoms, dtype=np.float64)

    for idx in prange(num_atoms):
        access_set = access_sets[idx]
        access_num = 0.0
        atom_claims = np.zeros((num_atoms, 27), dtype=np.float64)
        touched = np.zeros((num_atoms, 27), dtype=np.bool_)
        touched_a = []
        touched_i = []

        if access_set.shape[1] == 2:
            for r in range(access_set.shape[0]):
                local_idx = access_set[r, 0]
                local_image = access_set[r, 1]
                li0 = INT_TO_IMAGE[int(local_image), 0]
                li1 = INT_TO_IMAGE[int(local_image), 1]
                li2 = INT_TO_IMAGE[int(local_image), 2]
                charge = local_basin_charges[local_idx]
                access_num += charge
                local_overlap = bond_fractions[local_idx]
                for o in range(local_overlap.shape[0]):
                    ai = int(local_overlap[o, 0])
                    a_img = int(local_overlap[o, 1])
                    frac = local_overlap[o, 2]
                    mi = li0 + INT_TO_IMAGE[a_img, 0]
                    mj = li1 + INT_TO_IMAGE[a_img, 1]
                    mk = li2 + INT_TO_IMAGE[a_img, 2]
                    actual_image = IMAGE_TO_INT[mi, mj, mk]
                    if not touched[ai, actual_image]:
                        touched[ai, actual_image] = True
                        touched_a.append(ai)
                        touched_i.append(actual_image)
                    atom_claims[ai, actual_image] += charge * frac

        n_touched = len(touched_a)
        n_nonzero = 0
        for p in range(n_touched):
            if atom_claims[touched_a[p], touched_i[p]] != 0.0:
                n_nonzero += 1

        claims_out = np.empty((n_nonzero, 3), dtype=np.float64)
        species_claims = np.zeros(len(unique_species) + 1, dtype=np.float64)
        inv_access = 1.0 / access_num
        access_numbers[idx] = access_num

        # Keep row order deterministic: sort nonzero entries by (atom_idx, atom_image)
        nz_a = np.empty(n_nonzero, dtype=np.int64)
        nz_i = np.empty(n_nonzero, dtype=np.int64)
        keys = np.empty(n_nonzero, dtype=np.int64)
        pos = 0
        for p in range(n_touched):
            ai = touched_a[p]
            a_img = touched_i[p]
            if atom_claims[ai, a_img] != 0.0:
                nz_a[pos] = ai
                nz_i[pos] = a_img
                keys[pos] = ai * 27 + a_img
                pos += 1
        order = np.argsort(keys)
        for p in range(n_nonzero):
            op = order[p]
            ai = nz_a[op]
            a_img = nz_i[op]
            frac = atom_claims[ai, a_img] * inv_access
            claims_out[p, 0] = float(ai)
            claims_out[p, 1] = float(a_img)
            claims_out[p, 2] = frac
            if ai == idx and a_img == 13:
                species_claims[0] += frac
            else:
                species_claims[equiv_species[ai] + 1] += frac

        charge_claims[idx] = claims_out

        num_spec = len(species_claims)
        species_nums[idx] = num_spec
        index = 0.0
        for i in range(num_spec):
            frac = species_claims[i]
            for j in range(i + 1, num_spec):
                index += frac * species_claims[j]
        nonzero = 0
        for i in range(num_spec):
            if species_claims[i] != 0.0:
                nonzero += 1
        index *= 2 * nonzero / (nonzero - 1)
        connection_indices[idx] = index

    return charge_claims, access_numbers, connection_indices, species_nums
