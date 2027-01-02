# -*- coding: utf-8 -*-

import logging

import numpy as np

from baderkit.bader.methods.base import MethodBase
from baderkit.global_numba.basic import get_lowest_uint

from .weight_numba import get_weight_assignments


class WeightMethod(MethodBase):

    def _run_bader(self):
        """
        Assigns basin weights to each voxel and assigns charge using
        the weight method:
            M. Yu and D. R. Trinkle,
            Accurate and efficient algorithm for Bader charge integration,
            J. Chem. Phys. 134, 064111 (2011).
        """
        reference_grid = self.reference_grid
        charge_grid = self.charge_grid
        labels = self.labels
        images = self.images
        reference_data = reference_grid.total
        charge_data = charge_grid.total
        shape = reference_grid.shape
        nx, ny, nz = shape
        ny_nz = int(ny) * int(nz)

        # Cast int16 voxel coords to int64 before flattening to avoid overflow
        ext_vox = self.extrema_vox.astype(np.int64, copy=False)
        extrema_indices = np.sort(
            ext_vox[:, 0] * ny_nz + ext_vox[:, 1] * int(nz) + ext_vox[:, 2]
        )

        # Mark vacuum points
        vac_label_sentinel = np.iinfo(labels.dtype).max - 1
        if self.num_vacuum > 0:
            labels[self.vacuum_mask.ravel()] = vac_label_sentinel

        logging.info("Sorting Reference Data")
        if self.num_vacuum == 0:
            sorted_indices = np.argsort(reference_data.ravel(), kind="stable")
            if not self.use_minima:
                sorted_indices = np.flip(sorted_indices)
        else:
            non_vac_flat = ~self.vacuum_mask.ravel()
            non_vacuum_indices = np.flatnonzero(non_vac_flat)
            sorted_indices = np.argsort(
                reference_data.ravel()[non_vac_flat], kind="stable"
            )
            if not self.use_minima:
                sorted_indices = non_vacuum_indices[np.flip(sorted_indices)]
            else:
                sorted_indices = non_vacuum_indices[sorted_indices]

        neighbor_transforms, neighbor_dists, facet_areas, _ = (
            reference_grid.point_neighbor_voronoi_transforms
        )
        neighbor_alpha = facet_areas / neighbor_dists

        logging.info("Assigning Charges and Volumes")
        all_neighbor_transforms, all_neighbor_dists = (
            reference_grid.point_neighbor_transforms
        )

        labels, images, charges, volumes = get_weight_assignments(
            reference_data,
            labels,
            images,
            charge_data,
            sorted_indices,
            neighbor_transforms,
            neighbor_alpha,
            all_neighbor_transforms,
            all_neighbor_dists,
            self.extrema_mask,
            extrema_indices,
            use_minima=self.use_minima,
        )

        labels = labels.reshape(shape)
        unassigned_mask = labels == vac_label_sentinel
        vacuum_label = len(self.extrema_vox)
        dtype = get_lowest_uint(vacuum_label)
        labels[unassigned_mask] = vacuum_label

        charges /= shape.prod()
        volumes *= reference_grid.point_volume
        images = self.condense_images(images)
        images = images.reshape(shape)

        self._labels = labels.astype(dtype)
        self._images = images
        self._charges = charges
        self._volumes = volumes
        self._vacuum_charge = (
            self.charge_grid.total[unassigned_mask].sum() / shape.prod()
        )
        self._vacuum_volume = (
            self.num_vacuum / reference_grid.ngridpts
        ) * reference_grid.structure.volume
