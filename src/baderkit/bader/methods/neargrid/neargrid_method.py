# -*- coding: utf-8 -*-

import logging

import numpy as np

from baderkit.bader.methods.base import MethodBase
from baderkit.global_numba.basic import get_lowest_int, get_lowest_uint
from baderkit.global_numba.basins import (
    finalize_neargrid_labels,
    get_edges_w_flat_images,
)

from .neargrid_numba import (
    get_gradient_pointers_overdetermined,
    get_gradient_pointers_simple,
    refine_fast_neargrid,
)


class NeargridMethod(MethodBase):

    _use_overdetermined = False

    def _run_neargrid_assignment(self):
        """
        Shared near-grid gradient, root-finding, and edge-refinement pipeline
        reused by NeargridWeightMethod.
        """
        reference_grid = self.reference_grid
        reference_data = reference_grid.total
        labels = self.labels
        images = self.images
        shape = reference_grid.shape
        neighbor_transforms, neighbor_dists = reference_grid.point_neighbor_transforms

        logging.info("Calculating Gradients")
        if not self._use_overdetermined:
            labels, images, gradients = get_gradient_pointers_simple(
                data=reference_data,
                labels=labels,
                images=images,
                dir2lat=self.dir2lat,
                neighbor_dists=neighbor_dists,
                neighbor_transforms=neighbor_transforms,
                vacuum_mask=self.vacuum_mask,
                extrema_mask=self.extrema_mask,
                use_minima=self.use_minima,
            )
        else:
            cart_transforms = reference_grid.grid_to_cart(neighbor_transforms)
            norm_cart_transforms = (
                cart_transforms.T / np.linalg.norm(cart_transforms, axis=1)
            ).T
            inv_norm_cart_trans = np.linalg.pinv(norm_cart_transforms[:13])
            labels, images, gradients = get_gradient_pointers_overdetermined(
                data=reference_data,
                labels=labels,
                images=images,
                car2lat=self.car2lat,
                inv_norm_cart_trans=inv_norm_cart_trans,
                neighbor_dists=neighbor_dists,
                neighbor_transforms=neighbor_transforms,
                vacuum_mask=self.vacuum_mask,
                extrema_mask=self.extrema_mask,
                use_minima=self.use_minima,
            )

        logging.info("Finding Roots")
        labels, images = self.get_roots(labels, images)

        dtype = get_lowest_int(len(self.extrema_vox) + 1)
        labels = labels.reshape(shape).astype(dtype)

        logging.info("Starting Edge Refinement")
        labels += 1
        vacuum_label = len(self.extrema_vox) + 1
        refinement_mask = get_edges_w_flat_images(
            labeled_array=labels,
            images=images,
            neighbor_transforms=neighbor_transforms,
            vacuum_label=vacuum_label,
        )
        vacuum_mask = labels == vacuum_label
        refinement_mask[self.extrema_mask] = False
        labels[refinement_mask | vacuum_mask] = -labels[refinement_mask | vacuum_mask]
        labels, images = refine_fast_neargrid(
            data=reference_data,
            labels=labels,
            images=images,
            refinement_mask=refinement_mask,
            extrema_mask=self.extrema_mask,
            gradients=gradients,
            neighbor_dists=neighbor_dists,
            neighbor_transforms=neighbor_transforms,
            vacuum_label=-vacuum_label,
            use_minima=self.use_minima,
        )
        del gradients

        dtype = get_lowest_uint(len(self.extrema_vox))
        out_labels = np.empty(shape, dtype=dtype)
        finalize_neargrid_labels(labels, out_labels)
        del labels

        images = self.condense_images(images)
        images = images.reshape(shape)
        return out_labels, images, neighbor_transforms, vacuum_label - 1

    def _run_bader(self):
        """
        Assigns voxels to basins and calculates charge using the near-grid
        method:
            W. Tang, E. Sanville, and G. Henkelman
            A grid-based Bader analysis algorithm without lattice bias
            J. Phys.: Condens. Matter 21, 084204 (2009)
        """
        labels, images, _, _ = self._run_neargrid_assignment()
        self._labels = labels
        self._images = images

        logging.info("Assigning Charges and Volumes")
        self.get_basin_charges_and_volumes(labels)
