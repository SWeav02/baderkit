# -*- coding: utf-8 -*-

import logging

import numpy as np

from baderkit.bader.methods.neargrid.neargrid_method import NeargridMethod
from baderkit.global_numba.basins import get_edges_w_images

from .neargrid_weight_numba import (
    get_edge_charges_volumes,
    get_interior_basin_charges_and_volumes,
)


class NeargridWeightMethod(NeargridMethod):

    def _run_bader(self):
        """
        Assigns voxels to basins using the near-grid method and partitions
        edge voxel charges/volumes using the weight method.
        """
        reference_grid = self.reference_grid
        reference_data = reference_grid.total
        charge_data = self.charge_grid.total

        labels, images, neighbor_transforms, vacuum_label = (
            self._run_neargrid_assignment()
        )

        edge_mask = get_edges_w_images(
            labeled_array=labels,
            images=images,
            neighbor_transforms=neighbor_transforms,
            vacuum_label=vacuum_label,
        )

        logging.info("Assigning Interior Charge and Volume")
        charges, volumes, vacuum_charge, vacuum_volume = (
            get_interior_basin_charges_and_volumes(
                data=charge_data,
                labels=labels,
                extrema_num=len(self.extrema_vox),
                edge_mask=edge_mask,
            )
        )

        logging.info("Assigning Edge Charges and Volumes")
        voronoi_neighbor_transforms, voronoi_neighbor_dists, facet_areas, _ = (
            reference_grid.point_neighbor_voronoi_transforms
        )
        neighbor_alpha = facet_areas / voronoi_neighbor_dists

        edge_indices = np.argwhere(edge_mask)
        edge_data = reference_data[edge_mask]
        sorted_indices = np.argsort(edge_data, kind="stable")
        if self.use_minima:
            sorted_indices = np.flip(sorted_indices)

        charges, volumes = get_edge_charges_volumes(
            reference_data=reference_data,
            charge_data=charge_data,
            edge_indices=edge_indices,
            sorted_indices=sorted_indices,
            labels=labels,
            charges=charges,
            volumes=volumes,
            vacuum_label=vacuum_label,
            neighbor_transforms=voronoi_neighbor_transforms,
            neighbor_alpha=neighbor_alpha,
            use_minima=self.use_minima,
        )

        volumes = volumes * reference_grid.structure.volume / reference_grid.ngridpts
        charges = charges / reference_grid.ngridpts
        vacuum_volume = (
            vacuum_volume * reference_grid.structure.volume / reference_grid.ngridpts
        )
        vacuum_charge = vacuum_charge / reference_grid.ngridpts

        self._labels = labels
        self._images = images
        self._charges = charges
        self._volumes = volumes
        self._vacuum_charge = vacuum_charge
        self._vacuum_volume = vacuum_volume
