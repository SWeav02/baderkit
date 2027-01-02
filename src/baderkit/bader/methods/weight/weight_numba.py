# -*- coding: utf-8 -*-

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import (
    coords_to_flat,
    flat_to_coords,
    wrap_point,
    wrap_point_w_shift,
)
from baderkit.global_numba.basins import get_best_neighbor
from baderkit.global_numba.transforms import IMAGE_TO_INT, INT_TO_IMAGE


@njit(parallel=True, cache=True)
def _assign_weight_interior(
    reference_data,
    labels,
    images,
    flat_charge,
    sorted_indices,
    neighbor_transforms: NDArray[np.int64],
    all_neighbor_transforms,
    all_neighbor_dists,
    extrema_mask,
    extrema_indices,
    use_minima: bool,
):
    nx, ny, nz = reference_data.shape
    ny_nz = ny * nz
    num_coords = len(sorted_indices)
    num_transforms = len(neighbor_transforms)

    assert num_transforms <= 31
    higher_mask = np.zeros(num_coords, dtype=np.uint32)
    fallback_flag = np.uint32(1) << np.uint32(31)

    max_shift = 0
    for t in range(num_transforms):
        for c in range(3):
            v = abs(neighbor_transforms[t, c])
            if v > max_shift:
                max_shift = v

    charges = np.zeros(len(extrema_indices), dtype=np.float64)
    volumes = np.zeros(len(extrema_indices), dtype=np.float64)
    highest_neighs = np.empty(num_coords, dtype=np.uint8)
    unlabeled_value = np.iinfo(labels.dtype).max
    vacuum_label = unlabeled_value - 1

    # Pass 1: Identify strictly higher Voronoi neighbors (bitmask)
    for sorted_idx in prange(num_coords):
        idx = sorted_indices[sorted_idx]
        i, j, k = flat_to_coords(idx, ny_nz, nz)

        if extrema_mask[i, j, k]:
            continue

        base_value = reference_data[i, j, k]
        mask = np.uint32(0)
        highest_neigh = 13
        highest_val = -np.inf if not use_minima else np.inf
        interior = (
            (max_shift <= i < nx - max_shift)
            and (max_shift <= j < ny - max_shift)
            and (max_shift <= k < nz - max_shift)
        )

        for t in range(num_transforms):
            si = neighbor_transforms[t, 0]
            sj = neighbor_transforms[t, 1]
            sk = neighbor_transforms[t, 2]
            if interior:
                ii = i + si
                jj = j + sj
                kk = k + sk
            else:
                ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
            neigh_value = reference_data[ii, jj, kk]
            if (
                not use_minima
                and neigh_value <= base_value
                or use_minima
                and neigh_value >= base_value
            ):
                continue
            neigh_idx = coords_to_flat(ii, jj, kk, ny_nz, nz)
            if labels[neigh_idx] == vacuum_label:
                continue
            mask |= np.uint32(1) << np.uint32(t)
            if (
                not use_minima
                and neigh_value > highest_val
                or use_minima
                and neigh_value < highest_val
            ):
                csi = 1 if si > 1 else (-1 if si < -1 else si)
                csj = 1 if sj > 1 else (-1 if sj < -1 else sj)
                csk = 1 if sk > 1 else (-1 if sk < -1 else sk)
                highest_neigh = IMAGE_TO_INT[csi, csj, csk]
                highest_val = neigh_value

        if mask == 0:
            si, sj, sk, _, _, _ = get_best_neighbor(
                data=reference_data,
                i=i,
                j=j,
                k=k,
                neighbor_transforms=all_neighbor_transforms,
                neighbor_dists=all_neighbor_dists,
                use_minima=use_minima,
            )
            mask = fallback_flag
            highest_neigh = IMAGE_TO_INT[si, sj, sk]

        higher_mask[sorted_idx] = mask
        highest_neighs[sorted_idx] = highest_neigh

    # Pass 2: Assign interior points from highest to lowest
    edge_sorted_indices = []
    added_mask = np.zeros(len(extrema_indices), dtype=np.bool_)

    for sorted_idx in range(num_coords):
        idx = sorted_indices[sorted_idx]
        i, j, k = flat_to_coords(idx, ny_nz, nz)

        if extrema_mask[i, j, k]:
            ext_pos = np.searchsorted(extrema_indices, idx)
            if (
                ext_pos < len(extrema_indices)
                and extrema_indices[ext_pos] == idx
                and added_mask[ext_pos]
            ):
                continue
            label = labels[idx]
            root_idx = label if label != idx else idx
            root_pos = np.searchsorted(extrema_indices, root_idx)
            if not added_mask[root_pos]:
                added_mask[root_pos] = True
                labels[root_idx] = root_pos
                charges[root_pos] += flat_charge[root_idx]
                volumes[root_pos] += 1.0
            if idx != root_idx:
                labels[idx] = root_pos
                charges[root_pos] += flat_charge[idx]
                volumes[root_pos] += 1.0
            continue

        mask = higher_mask[sorted_idx]
        best_label = unlabeled_value
        is_vac = False

        if mask == fallback_flag:
            _, _, _, ni, nj, nk = get_best_neighbor(
                data=reference_data,
                i=i,
                j=j,
                k=k,
                neighbor_transforms=all_neighbor_transforms,
                neighbor_dists=all_neighbor_dists,
                use_minima=use_minima,
            )
            neigh = coords_to_flat(ni, nj, nk, ny_nz, nz)
            label = labels[neigh]
            if label == vacuum_label:
                is_vac = True
            elif label != unlabeled_value:
                best_label = label
        else:
            for t in range(num_transforms):
                if (mask & (np.uint32(1) << np.uint32(t))) == 0:
                    continue
                si = neighbor_transforms[t, 0]
                sj = neighbor_transforms[t, 1]
                sk = neighbor_transforms[t, 2]
                ii, jj, kk = wrap_point(i + si, j + sj, k + sk, nx, ny, nz)
                neigh = coords_to_flat(ii, jj, kk, ny_nz, nz)
                label = labels[neigh]
                if label == vacuum_label:
                    is_vac = True
                    continue
                if label == unlabeled_value:
                    best_label = unlabeled_value
                    break
                if label != best_label and best_label != unlabeled_value:
                    best_label = unlabeled_value
                    break
                best_label = label

        if best_label != unlabeled_value:
            labels[idx] = best_label
            charges[best_label] += flat_charge[idx]
            volumes[best_label] += 1.0
            h_img = highest_neighs[sorted_idx]
            si = INT_TO_IMAGE[h_img, 0]
            sj = INT_TO_IMAGE[h_img, 1]
            sk = INT_TO_IMAGE[h_img, 2]
            ni, nj, nk, si, sj, sk = wrap_point_w_shift(
                i + si, j + sj, k + sk, nx, ny, nz
            )
            neigh_idx = coords_to_flat(ni, nj, nk, ny_nz, nz)
            images[idx, 0] += si + images[neigh_idx, 0]
            images[idx, 1] += sj + images[neigh_idx, 1]
            images[idx, 2] += sk + images[neigh_idx, 2]
        elif is_vac:
            labels[idx] = vacuum_label
            h_img = highest_neighs[sorted_idx]
            si = INT_TO_IMAGE[h_img, 0]
            sj = INT_TO_IMAGE[h_img, 1]
            sk = INT_TO_IMAGE[h_img, 2]
            ni, nj, nk, si, sj, sk = wrap_point_w_shift(
                i + si, j + sj, k + sk, nx, ny, nz
            )
            neigh_idx = coords_to_flat(ni, nj, nk, ny_nz, nz)
            images[idx, 0] += si + images[neigh_idx, 0]
            images[idx, 1] += sj + images[neigh_idx, 1]
            images[idx, 2] += sk + images[neigh_idx, 2]
        else:
            edge_sorted_indices.append(sorted_idx)

    return (
        np.array(edge_sorted_indices, dtype=np.int64),
        highest_neighs,
        charges,
        volumes,
    )


@njit(parallel=True, cache=True)
def _assign_weight_edges(
    reference_data,
    labels,
    images,
    flat_charge,
    sorted_indices,
    edge_sorted_indices,
    highest_neighs,
    charges,
    volumes,
    neighbor_transforms: NDArray[np.int64],
    neighbor_alpha: NDArray[np.float64],
    all_neighbor_transforms,
    all_neighbor_dists,
    use_minima: bool,
):
    nx, ny, nz = reference_data.shape
    ny_nz = ny * nz
    full_num_coords = nx * ny * nz
    num_transforms = len(neighbor_transforms)
    num_edges = len(edge_sorted_indices)
    unlabeled_value = np.iinfo(labels.dtype).max
    vacuum_label = unlabeled_value - 1

    # Pass 3: Fluxes for exterior (edge) points only
    flux_array = np.empty((num_edges, num_transforms), dtype=np.float64)
    neigh_array = np.empty((num_edges, num_transforms), dtype=np.int64)
    neigh_nums = np.empty(num_edges, dtype=np.uint8)
    idx_to_edge = np.empty(full_num_coords, dtype=np.uint32)

    for edge_idx in prange(num_edges):
        sorted_idx = edge_sorted_indices[edge_idx]
        idx = sorted_indices[sorted_idx]
        idx_to_edge[idx] = edge_idx
        ei, ej, ek = flat_to_coords(idx, ny_nz, nz)
        base_value = reference_data[ei, ej, ek]
        total_flux = 0.0
        best_flux = 0.0
        best_neigh = 13
        neigh_num = 0
        for t in range(num_transforms):
            si = neighbor_transforms[t, 0]
            sj = neighbor_transforms[t, 1]
            sk = neighbor_transforms[t, 2]
            alpha = neighbor_alpha[t]
            ii, jj, kk = wrap_point(ei + si, ej + sj, ek + sk, nx, ny, nz)
            neigh_value = reference_data[ii, jj, kk]
            if (
                not use_minima
                and neigh_value <= base_value
                or use_minima
                and neigh_value >= base_value
            ):
                continue
            neigh_idx = coords_to_flat(ii, jj, kk, ny_nz, nz)
            neigh_label = labels[neigh_idx]
            if neigh_label == vacuum_label:
                continue

            flux = abs(neigh_value - base_value) * alpha
            if flux > best_flux:
                best_flux = flux
                csi = 1 if si > 1 else (-1 if si < -1 else si)
                csj = 1 if sj > 1 else (-1 if sj < -1 else sj)
                csk = 1 if sk > 1 else (-1 if sk < -1 else sk)
                best_neigh = IMAGE_TO_INT[csi, csj, csk]
            total_flux += flux

            if neigh_label == unlabeled_value:
                flux_array[edge_idx, neigh_num] = flux
                neigh_array[edge_idx, neigh_num] = -neigh_idx - 1
                neigh_num += 1
                continue

            found = False
            for nidx in range(neigh_num):
                if neigh_array[edge_idx, nidx] == neigh_label:
                    flux_array[edge_idx, nidx] += flux
                    found = True
                    break
            if not found:
                flux_array[edge_idx, neigh_num] = flux
                neigh_array[edge_idx, neigh_num] = neigh_label
                neigh_num += 1

        if neigh_num == 0:
            best_grad = -1.0
            si = sj = sk = 0
            ni, nj, nk = ei, ej, ek
            for t in range(all_neighbor_transforms.shape[0]):
                tsi = all_neighbor_transforms[t, 0]
                tsj = all_neighbor_transforms[t, 1]
                tsk = all_neighbor_transforms[t, 2]
                tni, tnj, tnk = wrap_point(ei + tsi, ej + tsj, ek + tsk, nx, ny, nz)
                tn_flat = coords_to_flat(tni, tnj, tnk, ny_nz, nz)
                if labels[tn_flat] == vacuum_label:
                    continue
                if use_minima:
                    grad = (
                        base_value - reference_data[tni, tnj, tnk]
                    ) / all_neighbor_dists[t]
                else:
                    grad = (
                        reference_data[tni, tnj, tnk] - base_value
                    ) / all_neighbor_dists[t]
                if grad > best_grad:
                    best_grad = grad
                    si, sj, sk = tsi, tsj, tsk
                    ni, nj, nk = tni, tnj, tnk
            neigh_idx = coords_to_flat(ni, nj, nk, ny_nz, nz)
            neigh_label = labels[neigh_idx]
            flux_array[edge_idx, 0] = 1.0
            best_neigh = IMAGE_TO_INT[si, sj, sk]
            if (
                neigh_label >= 0
                and neigh_label != unlabeled_value
                and neigh_label != vacuum_label
            ):
                neigh_array[edge_idx, 0] = neigh_label
            else:
                neigh_array[edge_idx, 0] = -neigh_idx - 1
            total_flux = 1.0
            neigh_num = 1

        neigh_nums[edge_idx] = neigh_num
        inv_flux = 1.0 / total_flux
        for m in range(neigh_num):
            flux_array[edge_idx, m] *= inv_flux
        highest_neighs[sorted_idx] = best_neigh

    # Pass 4: Edge weight propagation & assignment
    scratch_weights = np.zeros(len(charges), dtype=np.float64)
    weight_mask = np.zeros(len(charges), dtype=np.bool_)
    approx_charges = charges.copy()

    all_weights = []
    all_labels = []
    for edge_idx in range(num_edges):
        sorted_idx = edge_sorted_indices[edge_idx]
        idx = sorted_indices[sorted_idx]
        charge = flat_charge[idx]
        neigh_num = neigh_nums[edge_idx]

        current_labels = []
        for neigh_idx in range(neigh_num):
            flux = flux_array[edge_idx, neigh_idx]
            label = neigh_array[edge_idx, neigh_idx]
            if label >= 0:
                if not weight_mask[label]:
                    current_labels.append(label)
                    weight_mask[label] = True
                scratch_weights[label] += flux
                continue

            neigh_edge_idx = idx_to_edge[-label - 1]
            neigh_labels = all_labels[neigh_edge_idx]
            neigh_weights = all_weights[neigh_edge_idx]
            for nl, nw in zip(neigh_labels, neigh_weights):
                if not weight_mask[nl]:
                    current_labels.append(nl)
                    weight_mask[nl] = True
                scratch_weights[nl] += flux * nw

        current_labels_arr = np.sort(np.array(current_labels, dtype=np.int64))

        best_label = -1
        best_weight = 0.0
        total_weight = 0.0
        tied_labels = False
        tol = 1e-6
        reduced_labels = []
        reduced_weights = []

        for label in current_labels_arr:
            weight = scratch_weights[label]
            scratch_weights[label] = 0.0
            weight_mask[label] = False
            charges[label] += charge * weight
            volumes[label] += weight
            if weight < 1e-30:
                continue
            if weight > best_weight + tol:
                best_label = label
                best_weight = weight
                tied_labels = False
            elif weight > best_weight - tol:
                tied_labels = True
            reduced_weights.append(weight)
            reduced_labels.append(label)
            total_weight += weight

        if len(reduced_labels) > 26:
            weight_array = np.array(reduced_weights, dtype=np.float64)
            ordered_weights = np.argsort(weight_array)[-26:]
            total_weight = weight_array[ordered_weights].sum()
            reduced_weights = [reduced_weights[i] for i in ordered_weights]
            reduced_labels = [reduced_labels[i] for i in ordered_weights]

        inv_tw = 1.0 / total_weight
        reduced_weights = [w * inv_tw for w in reduced_weights]
        all_weights.append(reduced_weights)
        all_labels.append(reduced_labels)

        if not tied_labels:
            labels[idx] = best_label
            approx_charges[best_label] += charge
        else:
            best_improvement = -1.0
            for label, weight in zip(reduced_labels, reduced_weights):
                if weight < best_weight - tol:
                    continue
                diff = approx_charges[label] - charges[label]
                before = abs(diff)
                after = abs(diff + charge)
                improvement = (before - after) / charges[label]
                if improvement > best_improvement + tol:
                    best_improvement = improvement
                    best_label = label
            labels[idx] = best_label
            approx_charges[best_label] += charge

        h_img = highest_neighs[sorted_idx]
        si = INT_TO_IMAGE[h_img, 0]
        sj = INT_TO_IMAGE[h_img, 1]
        sk = INT_TO_IMAGE[h_img, 2]
        i, j, k = flat_to_coords(idx, ny_nz, nz)
        ni, nj, nk, si, sj, sk = wrap_point_w_shift(i + si, j + sj, k + sk, nx, ny, nz)
        neigh_idx = coords_to_flat(ni, nj, nk, ny_nz, nz)

        if labels[neigh_idx] != best_label:
            highest_neigh = -1
            highest_val = -np.inf if not use_minima else np.inf
            for t in range(num_transforms):
                ti = neighbor_transforms[t, 0]
                tj = neighbor_transforms[t, 1]
                tk = neighbor_transforms[t, 2]
                ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
                    i + ti, j + tj, k + tk, nx, ny, nz
                )
                neigh_value = reference_data[ii, jj, kk]
                if (
                    not use_minima
                    and neigh_value > highest_val
                    or use_minima
                    and neigh_value < highest_val
                ):
                    n_flat = coords_to_flat(ii, jj, kk, ny_nz, nz)
                    if labels[n_flat] != best_label:
                        continue
                    highest_neigh = n_flat
                    highest_val = neigh_value
                    si = ssi
                    sj = ssj
                    sk = ssk
            if highest_neigh == -1:
                for t in range(all_neighbor_transforms.shape[0]):
                    ti = all_neighbor_transforms[t, 0]
                    tj = all_neighbor_transforms[t, 1]
                    tk = all_neighbor_transforms[t, 2]
                    ii, jj, kk, ssi, ssj, ssk = wrap_point_w_shift(
                        i + ti, j + tj, k + tk, nx, ny, nz
                    )
                    n_flat = coords_to_flat(ii, jj, kk, ny_nz, nz)
                    if labels[n_flat] == best_label:
                        neigh_value = reference_data[ii, jj, kk]
                        if (
                            highest_neigh == -1
                            or (not use_minima and neigh_value > highest_val)
                            or (use_minima and neigh_value < highest_val)
                        ):
                            highest_neigh = n_flat
                            highest_val = neigh_value
                            si = ssi
                            sj = ssj
                            sk = ssk
            if highest_neigh == -1:
                neigh_idx = idx
                si = sj = sk = 0
            else:
                neigh_idx = highest_neigh

        images[idx, 0] += si + images[neigh_idx, 0]
        images[idx, 1] += sj + images[neigh_idx, 1]
        images[idx, 2] += sk + images[neigh_idx, 2]

    return labels, images, charges, volumes


def get_weight_assignments(
    reference_data,
    labels,
    images,
    charge_data,
    sorted_indices,
    neighbor_transforms: NDArray[np.int64],
    neighbor_alpha: NDArray[np.float64],
    all_neighbor_transforms,
    all_neighbor_dists,
    extrema_mask,
    extrema_indices,
    use_minima: bool = False,
):
    flat_charge = charge_data.ravel()
    edge_sorted_indices, highest_neighs, charges, volumes = _assign_weight_interior(
        reference_data,
        labels,
        images,
        flat_charge,
        sorted_indices,
        neighbor_transforms,
        all_neighbor_transforms,
        all_neighbor_dists,
        extrema_mask,
        extrema_indices,
        use_minima,
    )
    return _assign_weight_edges(
        reference_data,
        labels,
        images,
        flat_charge,
        sorted_indices,
        edge_sorted_indices,
        highest_neighs,
        charges,
        volumes,
        neighbor_transforms,
        neighbor_alpha,
        all_neighbor_transforms,
        all_neighbor_dists,
        use_minima,
    )
