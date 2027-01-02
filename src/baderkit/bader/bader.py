# -*- coding: utf-8 -*-

import importlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from numpy.typing import NDArray

from baderkit._base_analysis import BaseAnalysis
from baderkit.global_numba.basic import get_lowest_uint, merge_frac_coords_weighted
from baderkit.global_numba.basins import (
    assign_basins_to_atoms_numba,
    get_edges_w_images,
    get_min_avg_surface_dists,
    get_neighboring_basin_surface_area,
    get_thin_basin_edges,
    update_labels_and_images,
)
from baderkit.global_numba.betti_numbers import (
    get_all_betti_numbers_scanning,
)
from baderkit.global_numba.persistence import (
    get_persistence_groups,
)
from baderkit.global_numba.transforms import IMAGE_TO_INT
from baderkit.toolkit import Structure
from baderkit.toolkit.formats import write_padded_tsv

from .methods import BaderMethod

if TYPE_CHECKING:
    import pandas as pd

# This allows for Self typing and is compatible with python 3.10
Self = TypeVar("Self", bound="Bader")

# TODO:
# - Add periodicity options (i.e. on vs. off etc.)
# - Improve docstrings, especially for write methods, so that they show kwargs


class Bader(BaseAnalysis):
    """
    Class for running Bader analysis on a regular grid. For information on each
    method, see our [docs](https://sweav02.github.io/baderkit/)

    Parameters
    ----------
    charge_grid : Grid
        The Grid object with the charge density that will be integrated.
    total_charge_grid : Grid | None, optional
        The Grid object used for determining vacuum regions in the system. For
        pseudopotential codes this represents the total electron density and should
        be provided whenever possible. If None, defaults to the charge_grid.
    reference_grid : Grid | None, optional
        The Grid object whose values will be used to construct the basins. This
        should typically only be set when partitioning functions other than the
        charge density (e.g. ELI-D, ELF, etc.).If None, defaults to the
        total_charge_grid.
    valence_counts : dict | None, optional
        A dictionary where each key is an atomic species in the system and each
        value is the number of valence electrons used in the pseudo potential.
        This is used for methods that calculate oxidation states.
    method : str | Method, optional
        The algorithm to use for generating bader basins.
    vacuum_tol : float | bool, optional
        If a float is provided, this is the value below which a point will
        be considered part of the vacuum. If a bool is provided, no vacuum
        will be used on False, and the default tolerance (0.001) will be used on True.
    nna_cutoff : float | bool, optional
        If a float is provided, any basins found at a distance in Angstroms greater
        than this cutoff will be considered non-nuclear attractors. If any are
        found, dummy atoms will be appended to the structure and regarded as
        separate species. If a bool is provided, NNAs will be assigned to the
        nearest atom on False or a default value (1 Ang) will be used on True.
    persistence_tol : float, optional
        It is common for false maxima to be found using only nearest neighbor
        points. To deal with this we combine pairs of basins that have low
        topological persistence.

        The persistence score is calculated as:

            score = abs(lower_max - connection_value) / connection_value



    """

    _method_kwargs = [
        "method",
        "nna_cutoff",
        "persistence_tol",
    ]

    _maxima_results = [
        "maxima_frac",
        "maxima_center_frac",
        "maxima_cart",
        "maxima_vox",
        "maxima_charge_values",
        "maxima_ref_values",
        "maxima_betti_cutoffs",
        "maxima_betti_numbers",
        "basin_charges",
        "basin_volumes",
        "basin_min_surface_distances",
        "basin_avg_surface_distances",
        "basin_surface_areas",
        "basin_contact_surface_areas",
    ]

    _minima_results = [
        "minima_frac",
        "minima_cart",
        "minima_vox",
        "minima_charge_values",
        "minima_ref_values",
        "minima_betti_cutoffs",
        "minima_betti_numbers",
    ]

    _saddle_results = [
        # saddle props
        "saddle1_frac",
        "saddle1_cart",
        "saddle1_vox",
        "saddle2_frac",
        "saddle2_cart",
        "saddle2_vox",
        "saddle1_ref_values",
        "saddle2_ref_values",
        "saddle1_connections",
        "saddle2_connections",
    ]

    _atom_results = [
        "atom_charges",
        "atom_volumes",
        "oxidation_states",
        "basin_atoms",
        "basin_atom_dists",
        "atom_min_surface_distances",
        "atom_avg_surface_distances",
        "atom_surface_areas",
        "atom_contact_surface_areas",
        "total_electron_number",
    ]

    _nonsummary_results = [
        # maxima properties
        "maxima_basin_labels",
        "maxima_basin_images",
        "ongrid_maxima_groups",
        "maxima_persistence_values",
        "maxima_betti_groups",
        # minima properties
        "minima_basin_labels",
        "minima_basin_images",
        "ongrid_minima_groups",
        "minima_persistence_values",
        "minima_betti_groups",
        # saddle props
        # edge props
        "basin_edges",
        "atom_edges",
        # atom props
        "atom_labels",
        "atom_images",
    ]

    _reset_props = (
        _maxima_results
        + _minima_results
        + _saddle_results
        + _atom_results
        + _nonsummary_results
    )
    _summary_props = [
        "atom_results",
        "maxima_results",
    ]

    def __init__(
        self,
        method: str | BaderMethod = BaderMethod.default,
        nna_cutoff: float | bool = False,
        persistence_tol: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # ensure the method is valid
        valid_methods = [m.value for m in BaderMethod]
        if isinstance(method, BaderMethod):
            self._method = method
        elif method in valid_methods:
            self._method = BaderMethod(method)
        else:
            raise ValueError(
                f"Invalid method '{method}'. Available options are: {valid_methods}"
            )

        if nna_cutoff is True:
            nna_cutoff = 1.0
        self._nna_cutoff = nna_cutoff
        self._persistence_tol = persistence_tol

        # whether or not to use overdetermined gradients in neargrid methods.
        self._use_overdetermined = False

    ###########################################################################
    # Set Properties
    ###########################################################################

    @property
    def method(self) -> str:
        """

        Returns
        -------
        str
            The algorithm to use for generating bader basins. If None, defaults
            to neargrid.

        """
        return self._method

    @method.setter
    def method(self, value: str | BaderMethod):
        # Support both BaderMethod instances and their string values
        valid_values = [m.value for m in BaderMethod]
        if isinstance(value, BaderMethod):
            self._method = value
        elif value in valid_values:
            self._method = BaderMethod(value)
        else:
            raise ValueError(
                f"Invalid method '{value}'. Available options are: {valid_values}"
            )
        self._reset_properties(
            exclude_properties=[
                "vacuum_mask",
                "num_vacuum",
                "vacuum_charge",
                "vacuum_volume",
            ]
        )

    @property
    def nna_cutoff(self) -> float:
        """

        Returns
        -------
        float
            The distance cutoff in angstroms above which a basin will be considered
            a non-nuclear attractor.

            If a float is provided, any basins found at a distance in Angstroms greater
            than this cutoff will be considered non-nuclear attractors. If any are
            found, dummy atoms will be appended to the structure and regarded as
            separate species. If a bool is provided, NNAs will be assigned to the
            nearest atom on False or a default value (1 Ang) will be used on True.

        """
        return self._nna_cutoff

    @nna_cutoff.setter
    def nna_cutoff(self, value: float):
        self._nna_cutoff = value
        # reset atom properties
        self._reset_properties(
            include_properties=[
                "structure",
                "atom_edges",
                "atom_surface_areas",
                "atom_contact_surface_areas",
                "basin_atoms",
                "basin_atom_dists",
                "atom_labels",
                "atom_charges",
                "atom_volumes",
                "atom_min_surface_distances",
                "atom_avg_surface_distances",
            ]
        )

    @property
    def persistence_tol(self) -> float:
        """

        Returns
        -------
        float
            It is common for false maxima to be found using only nearest neighbor
            points. To deal with this we combine pairs of basins that have low
            topological persistence.

            The persistence score is calculated as:

                score = (lower_maximum - connection_value) / connection_value


        """
        return self._persistence_tol

    @persistence_tol.setter
    def persistence_tol(self, value: float):
        self._persistence_tol = value
        # reset atom properties
        self._reset_properties(
            exclude_properties=[
                "vacuum_mask",
                "num_vacuum",
                "vacuum_charge",
                "vacuum_volume",
                "structure",
            ]
        )

    ###########################################################################
    # Maxima Basin Properties
    ###########################################################################

    @property
    def maxima_basin_labels(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            A 3D array of the same shape as the reference grid with entries
            representing the basin the voxel belongs to.

        """
        if self._maxima_basin_labels is None:
            self._run_maxima_bader()
        return self._maxima_basin_labels

    @property
    def maxima_basin_images(self) -> NDArray[int]:
        """

        Returns
        -------
        NDArray[int]
            a 3D array of the same shape as the reference grid with entries
            representing which periodic neighbor each point is assigned to. For
            example, a point may be assigned to atom 0, but following the gradient
            leads to atom zero in the unit cell at (1, 0, 0). Images are represented
            by integers to save memory and follow the values created by itertools:
                0: [-1, -1, -1]
                 1: [-1, -1,  0]
                 2: [-1, -1,  1]
                 3: [-1,  0, -1]
                 4: [-1,  0,  0]
                 5: [-1,  0,  1]
                 6: [-1,  1, -1]
                 7: [-1,  1,  0]
                 8: [-1,  1,  1]
                 9: [ 0, -1, -1]
                10: [ 0, -1,  0]
                11: [ 0, -1,  1]
                12: [ 0,  0, -1]
                13: [ 0,  0,  0]
                14: [ 0,  0,  1]
                15: [ 0,  1, -1]
                16: [ 0,  1,  0]
                17: [ 0,  1,  1]
                18: [ 1, -1, -1]
                19: [ 1, -1,  0]
                20: [ 1, -1,  1]
                21: [ 1,  0, -1]
                22: [ 1,  0,  0]
                23: [ 1,  0,  1]
                24: [ 1,  1, -1]
                25: [ 1,  1,  0]
                26: [ 1,  1,  1]

        """
        if self._maxima_basin_images is None:
            self._run_maxima_bader()
        return self._maxima_basin_images

    @property
    def maxima_vox(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The grid coordinates of each attractor.

        """
        if self._maxima_vox is None:
            self._run_maxima_bader()
        return self._maxima_vox

    @property
    def maxima_frac(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The fractional coordinates of each attractor.

        """
        if self._maxima_frac is None:
            self._run_maxima_bader()
        return self._maxima_frac

    @property
    def maxima_center_frac(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            The fractional coordinates of the "center of mass" for each maximum.
            This is used when calculating the distance to each atom and is important
            in systems where some basins do not have point attractors (e.g. ELF, LOL, etc.)

        """
        if self._maxima_center_frac is None:
            weighted_frac = []
            for coords, ref_coord in zip(self.maxima_betti_groups, self.maxima_frac):
                # get values at coords
                values = self.reference_grid.total[
                    coords[:, 0],
                    coords[:, 1],
                    coords[:, 2],
                ]
                frac_coords = coords / self.reference_grid.shape

                weighted = merge_frac_coords_weighted(
                    frac_coords=frac_coords,
                    values=values,
                    ref_coord=ref_coord,
                    wrap=False,
                )
                weighted = np.round(weighted, 6)

                weighted_frac.append(weighted)
            self._maxima_center_frac = np.array(weighted_frac)

        return self._maxima_center_frac

    @property
    def maxima_cart(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[int]
            The cartesian coordinates of each attractor.

        """
        if self._maxima_cart is None:
            self._maxima_cart = self.reference_grid.frac_to_cart(self.maxima_frac)
        return self._maxima_cart

    @property
    def maxima_charge_values(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The charge data value at each maximum.

        """
        if self._maxima_charge_values is None:
            self._maxima_charge_values = self.charge_grid.total[
                self.maxima_vox[:, 0],
                self.maxima_vox[:, 1],
                self.maxima_vox[:, 2],
            ]
        return self._maxima_charge_values.round(10)

    @property
    def maxima_ref_values(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The reference data value at each maximum. If the maximum is
            off grid, this value will be interpolated.

        """
        if self._maxima_ref_values is None:
            # we get these values during each bader method anyways, so
            # we run this here.
            self._maxima_ref_values = self.reference_grid.total[
                self.maxima_vox[:, 0],
                self.maxima_vox[:, 1],
                self.maxima_vox[:, 2],
            ]
        return self._maxima_ref_values

    @property
    def ongrid_maxima_groups(self) -> NDArray[int]:
        """

        Returns
        -------
        NDArray[int]
            In many systems multiple nearby points will be found to be maxima
            usually due to voxelation. We combine these maxima into one with a
            persistence metric. This property provides all of the "false" maxima
            that are associated with the final maxima list.

            For scalar fields like the ELF, LOL, or ELI-D, there may also be
            ring and cage-like maxima that are not well described by a single
            point. This also provides some indication of these maxima.

        """
        if self._ongrid_maxima_groups is None:
            self._run_maxima_bader()
        return self._ongrid_maxima_groups

    @property
    def maxima_betti_groups(self) -> list[NDArray[np.int64]]:
        """

        Returns
        -------
        TYPE
            A list of Nx3 arrays where each array represents the grid indices of voxels
            that are within each maximas persistence threshold.

        """
        # TODO: Update this to be the exact value at which each group has its
        # betti number

        if self._maxima_betti_groups is None:
            # use a relatively high tolerance
            tol = 0.02
            # get groups
            maxima_groups = self.ongrid_maxima_groups
            maxima_values = self.maxima_ref_values
            # get the lowest value that the maximum would connect to with the
            # current persistence tol
            persistence_values = []
            for group, max_val in zip(maxima_groups, maxima_values):
                group_vals = self.reference_grid.total[
                    group[:, 0],
                    group[:, 1],
                    group[:, 2],
                ]
                valid_mask = (abs(max_val - group_vals) / group_vals) - 1e-12 <= tol
                best_val = group_vals[valid_mask].min()
                # get lowest possible persistence below this value
                # (max_val - val) / val < persistence_tol
                # --> val = max_val / (1+persistence_tol)
                persistence_values.append(best_val / (1 + self.persistence_tol))
            persistence_values = np.array(persistence_values)

            self._maxima_betti_groups = get_persistence_groups(
                labels=self.maxima_basin_labels,
                data=self.reference_grid.total,
                persistence_cutoffs=persistence_values,
                extrema_vox=self.maxima_vox,
                use_minima=False,
            )
        return self._maxima_betti_groups

    @property
    def maxima_betti_cutoffs(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            The highest value at which each maximum retains its betti number.
            Below this value, the maximum's basin fractures into smaller basins.
            These basins are combined based on the persistence cutoff and are
            generally artifacts of the grid rather than significant features.

        """

        if self._maxima_betti_cutoffs is None:
            self._get_betti_numbers(False)
        return self._maxima_betti_cutoffs

    @property
    def maxima_betti_numbers(self):
        """

        Returns
        -------
        NDArray[np.float64]
            The betti number of each maximum. Basins are combined based on the
            persistence cutoff and may form shapes that are not well represented
            by a point. We currently force extrema to be one of the following:
                - point: (1, 0, 0)
                - ring: (1, 1, 0)
                - cage: (1, 0, 1)
            Many other topologies are possible, but are unrealistic for extrema
            found in the charge density or localization functions (ELF, ELI-D, etc.)

        """
        if self._maxima_betti_numbers is None:
            self._get_betti_numbers(False)
        return self._maxima_betti_numbers

    @property
    def basin_charges(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The charges assigned to each attractor.

        """
        if self._basin_charges is None:
            self._run_maxima_bader()
        return self._basin_charges.round(10)

    @property
    def basin_volumes(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The volume assigned to each attractor.

        """
        if self._basin_volumes is None:
            self._run_maxima_bader()
        return self._basin_volumes.round(10)

    @property
    def basin_min_surface_distances(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The distance from each basin maxima to the nearest point on
            the basins surface

        """
        if self._basin_min_surface_distances is None:
            self._get_basin_surface_distances()
        return self._basin_min_surface_distances.round(10)

    @property
    def basin_avg_surface_distances(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The avg distance from each basin maxima to the edges of its basin

        """
        if self._basin_avg_surface_distances is None:
            self._get_basin_surface_distances()
        return self._basin_avg_surface_distances.round(10)

    @property
    def basin_atoms(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The atom index of each basin is assigned to.

        """
        if self._basin_atoms is None:
            self.run_atom_assignment()
        return self._basin_atoms

    @property
    def basin_atom_dists(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The distance from each attractor to the nearest atom

        """
        if self._basin_atom_dists is None:
            self.run_atom_assignment()
        return self._basin_atom_dists.round(10)

    @property
    def basin_edges(self) -> NDArray[np.bool_]:
        """

        Returns
        -------
        NDArray[np.bool_]
            A mask with the same shape as the input grids that is True at points
            on basin edges.

        """
        if self._basin_edges is None:
            self._basin_edges = get_edges_w_images(
                labeled_array=self.maxima_basin_labels,
                images=self.maxima_basin_images,
                vacuum_label=len(self.maxima_frac),
                neighbor_transforms=self.reference_grid.point_neighbor_transforms[0],
            )
        return self._basin_edges

    @property
    def basin_contact_surface_areas(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            A 2D array with indices i, j where i is the basin index, j is the neighboring
            basin index, and the entry at i, j is the total area in contact between
            these labels. One extra index is added that stores the number of connections
            to the vacuum.

            This value is calculated using voronoi cells of the voxels to
            approximate the shared area between a voxel point and a neighbor in
            another basin.

        """
        if self._basin_contact_surface_areas is None:
            neighbor_transforms, _, neighbor_areas, _ = (
                self.reference_grid.point_neighbor_voronoi_transforms
            )
            self._basin_contact_surface_areas = get_neighboring_basin_surface_area(
                labeled_array=self.maxima_basin_labels,
                neighbor_transforms=neighbor_transforms,
                neighbor_areas=neighbor_areas,
                label_num=len(self.maxima_frac),
            )
        return self._basin_contact_surface_areas.round(8)

    @property
    def basin_surface_areas(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            The approximate surface area of each basin.

            This value is calculated using voronoi cells of the voxels to
            approximate the shared area between a voxel point and a neighbor in
            another basin.

        """
        if self._basin_surface_areas is None:
            # get the contact surface area of each basin
            contact_surfaces = self.basin_contact_surface_areas
            # sum across axis 0 to get the total
            self._basin_surface_areas = np.sum(contact_surfaces, axis=1)
        return self._basin_surface_areas.round(8)

    ###########################################################################
    # Minima Basin Properties
    ###########################################################################
    @property
    def minima_basin_labels(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The equivalent of bader basins for the desending gradient to local
            minima. This is each minima's ascending manifold and can be used
            in combination with the bader basins to locate important topological
            features.

        """
        if self._minima_basin_labels is None:
            self._run_minima_bader()
        return self._minima_basin_labels

    @property
    def minima_basin_images(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The equivalent of the basin_images property for minima basins.

        """
        if self._minima_basin_images is None:
            self._run_minima_bader()
        return self._minima_basin_images

    @property
    def minima_vox(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The grid coordinates of each local minimum.

        """
        if self._minima_vox is None:
            self._run_minima_bader()
        return self._minima_vox

    @property
    def minima_frac(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The fractional coordinates of each local minimum.

        """
        if self._minima_frac is None:
            self._run_minima_bader()
        return self._minima_frac

    @property
    def minima_cart(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[int]
            The cartesian coordinates of each attractor.

        """
        if self._minima_cart is None:
            self._minima_cart = self.reference_grid.frac_to_cart(self.minima_frac)
        return self._minima_cart

    @property
    def minima_charge_values(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The charge data value at each maximum. If the maximum is
            off grid, this value will be interpolated.

        """

        if self._minima_charge_values is None:
            self._minima_charge_values = self.charge_grid.total[
                self.minima_vox[:, 0],
                self.minima_vox[:, 1],
                self.minima_vox[:, 2],
            ]
        return self._minima_charge_values.round(10)

    @property
    def minima_ref_values(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The reference data value at each maximum. If the maximum is
            off grid, this value will be interpolated.

        """
        if self._minima_ref_values is None:
            self._minima_ref_values = self.reference_grid.total[
                self.minima_vox[:, 0],
                self.minima_vox[:, 1],
                self.minima_vox[:, 2],
            ]
        return self._minima_ref_values.round(10)

    @property
    def ongrid_minima_groups(self) -> NDArray[int]:
        """

        Returns
        -------
        NDArray[int]
            In many systems multiple nearby points will be found to be minima
            usually due to voxelation. We combine these minima into one with a
            persistence metric. This property provides all of the "false" minima
            that are associated with the final minima list.

            For scalar fields like the ELF, LOL, or ELI-D, there may also be
            ring and cage-like minima that are not well described by a single
            point. This also provides some indication of these minima.

        """
        if self._ongrid_minima_groups is None:
            self._run_minima_bader()
        return self._ongrid_minima_groups

    @property
    def minima_betti_groups(self) -> list[NDArray[np.int64]]:
        """

        Returns
        -------
        TYPE
            A list of Nx3 arrays where each array represents the grid indices of voxels
            that are within each minimas persistence threshold.

        """

        if self._minima_betti_groups is None:
            tol = max(self.persistence_tol, 0)
            # self._run_minima_bader()
            # get groups
            minima_groups = self.ongrid_minima_groups
            minima_values = self.minima_ref_values
            # get the lowest value that the maximum would connect to with the
            # current persistence tol
            persistence_values = []
            for group, min_val in zip(minima_groups, minima_values):
                group_vals = self.reference_grid.total[
                    group[:, 0],
                    group[:, 1],
                    group[:, 2],
                ]
                valid_mask = ((group_vals - min_val) / group_vals) - 1e-12 <= tol
                best_val = group_vals[valid_mask].max()
                # get lowest possible persistence below this value
                # (val - max_val) / val < persistence_tol
                # --> val = max_val / (1+persistence_tol)
                persistence_values.append(best_val / (1 - self.persistence_tol))
            persistence_values = np.array(persistence_values)

            self._minima_betti_groups = get_persistence_groups(
                labels=self.minima_basin_labels,
                data=self.reference_grid.total,
                persistence_cutoffs=persistence_values,
                extrema_vox=self.minima_vox,
                use_minima=True,
            )
        return self._minima_betti_groups

    @property
    def minima_betti_cutoffs(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            The lowest value at which each minimum retains its betti number.
            Above this value, the minimum's basin fractures into smaller basins.
            These basins are combined based on the persistence cutoff and are
            generally artifacts of the grid rather than significant features.

        """

        if self._minima_betti_cutoffs is None:
            self._get_betti_numbers(True)
        return self._minima_betti_cutoffs

    @property
    def minima_betti_numbers(self):
        """

        Returns
        -------
        NDArray[np.float64]
            The betti number of each minimum. Basins are combined based on the
            persistence cutoff and may form shapes that are not well represented
            by a point. We currently force extrema to be one of the following:
                - point: (1, 0, 0)
                - ring: (1, 1, 0)
                - cage: (1, 0, 1)
            Many other topologies are possible, but are unrealistic for extrema
            found in the charge density or localization functions (ELF, ELI-D, etc.)

        """
        if self._minima_betti_numbers is None:
            self._get_betti_numbers(True)
        return self._minima_betti_numbers

    ###########################################################################
    # Saddle Properties (computed lazily on first access)
    ###########################################################################

    @property
    def saddle1_vox(self) -> NDArray[int]:
        """
        Grid coordinates of the type 1 saddles found in the system.
        """
        if self._saddle1_vox is None:
            self._compute_saddles(use_minima=True)
        return self._saddle1_vox.round(10)

    @property
    def saddle1_frac(self) -> NDArray[int]:
        """
        Fractional coordinates of the type 1 saddles found in the system.
        """
        if self._saddle1_frac is None:
            self._compute_saddles(use_minima=True)
        return self._saddle1_frac.round(10)

    @property
    def saddle1_cart(self) -> NDArray[int]:
        """
        Cartesian coordinates of the type 1 saddles found in the system.
        """
        if self._saddle1_cart is None:
            self._saddle1_cart = self.reference_grid.frac_to_cart(self.saddle1_frac)
        return self._saddle1_cart.round(10)

    @property
    def saddle2_vox(self) -> NDArray[int]:
        """
        Voxel coordinates of the type 2 saddles found in the system.
        """
        if self._saddle2_vox is None:
            self._compute_saddles(use_minima=False)
        return self._saddle2_vox.round(10)

    @property
    def saddle2_frac(self) -> NDArray[int]:
        """
        Fractional coordinates of the type 2 saddles found in the system.
        """
        if self._saddle2_frac is None:
            self._compute_saddles(use_minima=False)
        return self._saddle2_frac.round(10)

    @property
    def saddle2_cart(self) -> NDArray[int]:
        """
        Cartesian coordinates of the type 2 saddles found in the system.
        """
        if self._saddle2_cart is None:
            self._saddle2_cart = self.reference_grid.frac_to_cart(self.saddle2_frac)
        return self._saddle2_cart.round(10)

    @property
    def saddle1_ref_values(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The reference data value at each saddle1.

        """
        if self._saddle1_ref_values is None:
            if len(self.saddle1_vox) == 0:
                self._saddle1_ref_values = np.empty(0, dtype=np.float64)
            else:
                self._saddle1_ref_values = self.reference_grid.total[
                    self.saddle1_vox[:, 0],
                    self.saddle1_vox[:, 1],
                    self.saddle1_vox[:, 2],
                ]

        return self._saddle1_ref_values.round(10)

    @property
    def saddle2_ref_values(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The reference data value at each saddle2.

        """
        if self._saddle2_ref_values is None:
            if len(self.saddle2_vox) == 0:
                self._saddle2_ref_values = np.empty(0, dtype=np.float64)
            else:
                self._saddle2_ref_values = self.reference_grid.total[
                    self.saddle2_vox[:, 0],
                    self.saddle2_vox[:, 1],
                    self.saddle2_vox[:, 2],
                ]

        return self._saddle2_ref_values.round(10)

    @property
    def saddle1_connections(self) -> NDArray[int]:
        """

        Returns
        -------
        NDArray[int]
            An Nx4 array where the first two entries of each row represent
            the minima the saddle is connected to and the second two entries
            represent the periodic image.

        """
        if self._saddle1_connections is None:
            self._compute_saddles(use_minima=True)
        return self._saddle1_connections

    @property
    def saddle2_connections(self) -> NDArray[int]:
        """

        Returns
        -------
        NDArray[int]
            An Nx4 array where the first two entries of each row represent
            the maxima the saddle is connected to and the second two entries
            represent the periodic image.

        """
        if self._saddle2_connections is None:
            self._compute_saddles(use_minima=False)
        return self._saddle2_connections

    ###########################################################################
    # Atom Properties
    ###########################################################################
    @property
    def atom_labels(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            A 3D array of the same shape as the reference grid with entries
            representing the atoms the voxel belongs to.

            Note that for some methods (e.g. weight) some voxels have fractional
            assignments for each basin and this will not represent exactly how
            charges are assigned.

        """
        if self._atom_labels is None:
            self.run_atom_assignment()
        return self._atom_labels

    @property
    def atom_images(self) -> NDArray[int]:
        """

        Returns
        -------
        NDArray[int]
            a 3D array of the same shape as the reference grid with entries
            representing which periodic neighbor each point is assigned to. For
            example, a point may be assigned to atom 0, but following the gradient
            leads to atom zero in the unit cell at (1, 0, 0). Images are represented
            by integers to save memory and follow the values created by itertools:
                0: [-1, -1, -1]
                 1: [-1, -1,  0]
                 2: [-1, -1,  1]
                 3: [-1,  0, -1]
                 4: [-1,  0,  0]
                 5: [-1,  0,  1]
                 6: [-1,  1, -1]
                 7: [-1,  1,  0]
                 8: [-1,  1,  1]
                 9: [ 0, -1, -1]
                10: [ 0, -1,  0]
                11: [ 0, -1,  1]
                12: [ 0,  0, -1]
                13: [ 0,  0,  0]
                14: [ 0,  0,  1]
                15: [ 0,  1, -1]
                16: [ 0,  1,  0]
                17: [ 0,  1,  1]
                18: [ 1, -1, -1]
                19: [ 1, -1,  0]
                20: [ 1, -1,  1]
                21: [ 1,  0, -1]
                22: [ 1,  0,  0]
                23: [ 1,  0,  1]
                24: [ 1,  1, -1]
                25: [ 1,  1,  0]
                26: [ 1,  1,  1]

        """
        if self._atom_images is None:
            self.run_atom_assignment()
        return self._atom_images

    @property
    def atom_charges(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The charge assigned to each atom

        """
        if self._atom_charges is None:
            self.run_atom_assignment()
        return self._atom_charges.round(10)

    @property
    def atom_volumes(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The volume assigned to each atom

        """
        if self._atom_volumes is None:
            self.run_atom_assignment()
        return self._atom_volumes.round(10)

    @property
    def atom_min_surface_distances(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The distance from each atom to the nearest point on the atoms surface.

        """
        if self._atom_min_surface_distances is None:
            self._get_atom_surface_distances()
        return self._atom_min_surface_distances.round(10)

    @property
    def atom_avg_surface_distances(self) -> NDArray[float]:
        """

        Returns
        -------
        NDArray[float]
            The avg distance from each atom to the edges of its basin

        """
        if self._atom_avg_surface_distances is None:
            self._get_atom_surface_distances()
        return self._atom_avg_surface_distances.round(10)

    @property
    def atom_edges(self) -> NDArray[np.bool_]:
        """

        Returns
        -------
        NDArray[np.bool_]
            A mask with the same shape as the input grids that is True at points
            on atom edges.

        """
        if self._atom_edges is None:
            self._atom_edges = get_edges_w_images(
                labeled_array=self.atom_labels,
                images=self.maxima_basin_images,
                vacuum_label=len(self.structure),
                neighbor_transforms=self.reference_grid.point_neighbor_transforms[0],
            )
        return self._atom_edges

    @property
    def atom_contact_surface_areas(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            A 2D array with indices i, j where i is the atom index, j is the neighboring
            atom index, and the entry at i, j is the total area in contact between
            these labels. One extra index is added that stores the number of connections
            to the vacuum.

            This value is calculated using voronoi cells of the voxels to
            approximate the shared area between a voxel point and a neighbor in
            another atom.

        """
        if self._atom_contact_surface_areas is None:
            neighbor_transforms, _, neighbor_areas, _ = (
                self.reference_grid.point_neighbor_voronoi_transforms
            )
            self._atom_contact_surface_areas = get_neighboring_basin_surface_area(
                labeled_array=self.atom_labels,
                neighbor_transforms=neighbor_transforms,
                neighbor_areas=neighbor_areas,
                label_num=len(self.structure),
            )
        return self._atom_contact_surface_areas.round(8)

    @property
    def atom_surface_areas(self) -> NDArray[np.float64]:
        """

        Returns
        -------
        NDArray[np.float64]
            The approximate surface area of each atom.

            This value is calculated using voronoi cells of the voxels to
            approximate the shared area between a voxel point and a neighbor in
            another atom.

        """
        if self._atom_surface_areas is None:
            # get the contact surface area of each atom
            contact_surfaces = self.atom_contact_surface_areas
            # sum across axis 0 to get the total
            self._atom_surface_areas = np.sum(contact_surfaces, axis=1)
        return self._atom_surface_areas.round(8)

    @property
    def oxidation_states(self) -> NDArray[np.float64]:
        if not self.valence_counts:
            return None
        oxi_state_data = []
        for site, site_charge in zip(self.structure, self.atom_charges):
            element_str = site.specie.name
            oxi_state = self.valence_counts.get(element_str, 0.0) - site_charge
            oxi_state_data.append(oxi_state)

        return np.array(oxi_state_data)

    ###########################################################################
    # Other Properties
    ###########################################################################

    @property
    def total_electron_number(self) -> float:
        """

        Returns
        -------
        float
            The total number of electrons in the system calculated from the
            atom charges and vacuum charge. If this does not match the true
            total electron number within reasonable floating point error,
            there is a major problem.

        """

        return round(self.atom_charges.sum() + self.vacuum_charge, 10)

    @property
    def total_volume(self):
        """

        Returns
        -------
        float
            The total volume integrated in the system. This should match the
            volume of the structure. If it does not there may be a serious problem.

        """

        return round(self.atom_volumes.sum() + self.vacuum_volume, 10)

    ###########################################################################
    # Methods
    ###########################################################################

    @staticmethod
    def all_methods() -> list[str]:
        """

        Returns
        -------
        list[str]
            A list of the available methods.

        """

        return [i.value for i in BaderMethod]

    def _run_bader(self, use_minima: bool) -> None:
        """
        Runs the Bader algorithm for maxima or minima and saves results.
        """
        t0 = time.time()
        label_str = "Minima Bader" if use_minima else "Bader"
        logging.info(
            f"Beginning {label_str} Algorithm Using '{self.method.name}' Method"
        )
        module_name = self.method.replace("-", "_")
        class_name = (
            "".join(part.capitalize() for part in module_name.split("_")) + "Method"
        )
        mod = importlib.import_module(f"baderkit.bader.methods.{module_name}")
        Method = getattr(mod, class_name)

        method = Method(
            charge_grid=self.charge_grid,
            reference_grid=self.reference_grid,
            vacuum_mask=self.vacuum_mask,
            num_vacuum=self.num_vacuum,
            persistence_tol=self.persistence_tol,
            use_minima=use_minima,
        )
        if self._use_overdetermined:
            method._use_overdetermined = True
        results = method.run()

        ext_repl = "minima" if use_minima else "maxima"
        for key, value in results.items():
            if "extrema" in key:
                setattr(self, f"_{key.replace('extrema', ext_repl)}", value)
            elif not use_minima:
                setattr(self, f"_{key}", value)

        t1 = time.time()
        logging.info("Bader Algorithm Complete")
        logging.info(f"Time: {round(t1 - t0, 2)}")

    def _run_maxima_bader(self) -> None:
        self._run_bader(use_minima=False)

    def _run_minima_bader(self) -> None:
        self._run_bader(use_minima=True)

    def _compute_saddles(self, use_minima: bool) -> None:
        """Lazily locate, refine, and filter saddle points for maxima or minima basins."""
        from baderkit.global_numba.critical_points import (
            find_potential_saddle_points,
            get_saddle_connections,
            refine_critical_points,
            remove_adjacent_saddles,
        )
        from baderkit.global_numba.persistence import remove_low_persistence_saddles

        logging.info("Locating potential saddle points")
        t0 = time.time()
        if use_minima:
            labels = self.minima_basin_labels
            images = self.minima_basin_images
            extrema_vox = self.minima_vox
            saddle_morses = np.array((1, 11, 21, 22), dtype=np.int64)
            saddle_type = 1
        else:
            labels = self.maxima_basin_labels
            images = self.maxima_basin_images
            extrema_vox = self.maxima_vox
            saddle_morses = np.array((2, 10, 20, 21), dtype=np.int64)
            saddle_type = 2

        transforms, _ = self.reference_grid.point_neighbor_transforms
        edge_mask = get_thin_basin_edges(
            data=self.reference_grid.total,
            labels=labels,
            images=images,
            neighbor_transforms=transforms,
            use_minima=use_minima,
            vacuum_label=len(extrema_vox),
        )
        saddle_mask = find_potential_saddle_points(
            data=self.reference_grid.total,
            edge_mask=edge_mask,
            lattice=self.reference_grid.matrix,
            transforms=transforms,
            use_minima=use_minima,
        )
        saddle_vox = np.argwhere(saddle_mask)
        if len(saddle_vox) == 0:
            setattr(self, f"_saddle{saddle_type}_vox", np.empty((0, 3), dtype=np.int64))
            setattr(
                self, f"_saddle{saddle_type}_frac", np.empty((0, 3), dtype=np.float64)
            )
            setattr(
                self,
                f"_saddle{saddle_type}_connections",
                np.empty((0, 4), dtype=np.int16),
            )
            return

        saddle_connections = get_saddle_connections(
            saddle_coords=saddle_vox,
            data=self.reference_grid.total,
            labels=labels,
            images=images,
            use_minima=use_minima,
            vacuum_label=len(extrema_vox),
        )
        refined_coords, _, _ = refine_critical_points(
            critical_coords=saddle_vox,
            data=self.reference_grid.total,
            matrix=self.reference_grid.matrix,
            target_indices=saddle_morses,
            max_change=100,
            max_iter=300,
            grad_tol=5e-4,
            h=1.0,
            eig_rel_tol=1e-4,
        )
        shape = self.reference_grid.shape
        important = remove_adjacent_saddles(
            refined_vox=refined_coords,
            shape=shape,
        )
        refined_coords = refined_coords[important]
        saddle_connections = saddle_connections[important]

        saddle_vox = np.round(refined_coords).astype(np.int64) % shape
        if len(saddle_vox) > 0:
            saddle_vox, unique_indices = np.unique(
                saddle_vox, axis=0, return_index=True
            )
            saddle_connections = saddle_connections[unique_indices]
        saddle_mask[:] = False
        if len(saddle_vox) > 0:
            saddle_mask[saddle_vox[:, 0], saddle_vox[:, 1], saddle_vox[:, 2]] = True
            important = remove_low_persistence_saddles(
                data=self.reference_grid.total,
                labels=labels,
                saddle_mask=saddle_mask,
                saddle_vox=saddle_vox,
                persistence_tol=self.persistence_tol * 10,
                matrix=self.reference_grid.matrix,
                max_cart_offset=0.5,
                min_cart_offset=self.reference_grid.max_point_dist * 2,
                n_divide=3,
            )
            saddle_vox = saddle_vox[important]
            saddle_connections = saddle_connections[important]

        setattr(self, f"_saddle{saddle_type}_vox", saddle_vox)
        setattr(self, f"_saddle{saddle_type}_frac", saddle_vox / shape)
        setattr(self, f"_saddle{saddle_type}_connections", saddle_connections)
        t1 = time.time()
        logging.info("Saddle Location Complete")
        logging.info(f"Time: {round(t1 - t0, 2)}")

    def assign_basins_to_structure(
        self, structure: Structure, nna_cutoff: bool | float = False
    ):
        """
        Gets atom assignments for the provided structure.

        Parameters
        ----------
        structure : Structure
            The structure to assign basins to.
        nna_cutoff : bool | float, optional
            A distance cutoff. Any basins with maxima further from an atom than
            this value (in Angstroms) will be counted as its own species. Dummy
            atoms will be added to the structure. The default is False.

        Returns
        -------
        atom_labels : NDArray
            A 3D array with the same shape as the grid where each entry represents
            the atom that point belongs to.
        atom_charges : NDArray
            The charge assigned to each atom.
        atom_volumes : NDArray
            The volume assigned to each atom.
        basin_atoms : NDArray
            The atom each basin was assigned to.
        basin_atom_dists : NDArray
            The distance from each basin to the nearest atom.

        """
        if nna_cutoff is True:
            nna_cutoff = 1.0

        # Get basin and atom frac coords
        # NOTE: Must be the same coord that images assign to, aka not the center_frac
        basins = self.maxima_frac  # (N_basins, 3)
        atoms = structure.frac_coords  # (N_atoms, 3)

        L = structure.lattice.matrix  # (3, 3)
        max_dist = float(np.linalg.norm(L.sum(axis=0)) + 1.0)

        def get_atom_basins(atoms, basins):
            basin_atoms, basin_atom_dists = assign_basins_to_atoms_numba(
                np.ascontiguousarray(basins, dtype=np.float64),
                np.ascontiguousarray(atoms, dtype=np.float64),
                np.ascontiguousarray(L, dtype=np.float64),
                max_dist,
            )
            atom_fracs = atoms[basin_atoms]
            shifts = np.round(basins - atom_fracs).astype(int)
            return basin_atoms, basin_atom_dists, shifts

        basin_atoms, basin_atom_dists, shifts = get_atom_basins(atoms, basins)

        if nna_cutoff:
            for coords, dist in zip(basins, basin_atom_dists):
                if dist > nna_cutoff:
                    structure.append("X", coords)
            atoms = structure.frac_coords
            basin_atoms, basin_atom_dists, shifts = get_atom_basins(atoms, basins)

        shifts = IMAGE_TO_INT[shifts[:, 0], shifts[:, 1], shifts[:, 2]]
        label_dtype = get_lowest_uint(len(structure))
        base_labels = self.maxima_basin_labels
        if np.iinfo(base_labels.dtype).max <= len(structure):
            work_labels = base_labels.astype(label_dtype, copy=True)
        else:
            work_labels = base_labels.copy()
        atom_labels, atom_images = update_labels_and_images(
            labels=work_labels,
            images=self.maxima_basin_images.copy(),
            label_map=basin_atoms,
            image_map=shifts,
            new_vacuum_label=len(structure),
        )
        if atom_labels.dtype != label_dtype:
            atom_labels = atom_labels.astype(label_dtype)

        atom_charges = np.bincount(
            basin_atoms, weights=self.basin_charges, minlength=len(structure)
        )
        atom_volumes = np.bincount(
            basin_atoms, weights=self.basin_volumes, minlength=len(structure)
        )

        return (
            atom_labels,
            atom_images,
            atom_charges,
            atom_volumes,
            basin_atoms,
            basin_atom_dists,
        )

    def run_atom_assignment(self):
        """
        Assigns bader basins to this Bader objects structure.

        """
        # ensure bader has run (otherwise our time will include the bader time)
        self.maxima_frac

        # Default structure
        structure = self.structure

        t0 = time.time()
        logging.info("Assigning Atom Properties")
        # get basin assignments for this bader objects structure
        (
            atom_labels,
            atom_images,
            atom_charges,
            atom_volumes,
            basin_atoms,
            basin_atom_dists,
        ) = self.assign_basins_to_structure(structure, self.nna_cutoff)

        # Store everything
        self._basin_atoms = basin_atoms
        self._basin_atom_dists = basin_atom_dists
        self._atom_labels = atom_labels
        self._atom_images = atom_images
        self._atom_charges = atom_charges
        self._atom_volumes = atom_volumes
        logging.info("Atom Assignment Finished")
        t1 = time.time()
        logging.info(f"Time: {round(t1-t0, 2)}")

    def get_persistence_groups(self):
        """
        Gets the groups of voxels for each maximum and minimum that are within
        the extrema's basin and above/below the persistence value for that basin.
        The persistence value is defined as the value at which all voxelated
        maxima/minima (see ongrid_maxima_groups/ongrid_minima_groups) are connected

        Returns
        -------
        maxima_groups : list[NDArray[int64]]
            A list of Nx3 arrays where each array represents the grid indices of voxels
            that are within each maximas persistence threshold.
        minima_groups : list[NDArray[int64]]
            A list of Nx3 arrays where each array represents the grid indices of voxels
            that are within each minimas persistence threshold.

        """

        maxima_groups = get_persistence_groups(
            labels=self.maxima_basin_labels,
            data=self.reference_grid.total,
            persistence_cutoffs=self.maxima_persistence_values,
            extrema_vox=self.maxima_vox,
            use_minima=False,
        )

        minima_groups = get_persistence_groups(
            labels=self.minima_basin_labels,
            data=self.reference_grid.total,
            persistence_cutoffs=self.minima_persistence_values,
            extrema_vox=self.minima_vox,
            use_minima=True,
        )

        return maxima_groups, minima_groups

    def _get_betti_numbers(
        self,
        use_minima: bool,
    ):
        """
        The approximate betti numbers for an maxima and minima persistence
        groups. This is obtained by scanning through a persistence group's
        values from high to low and recording the betti numbers throughout.
        If a cage (1,0,1) or ring (1,1,0) is found at any point, the extremum
        is marked with this set. Otherwise, it is returned as a point (1,0,0).
        While other betti numbers are possible, we believe these are the
        only reasonable ones that should show up for very flat extrema in the
        ELF, ELI-D, LOL or other localization functions.

        Parameters
        ----------
        use_minima : bool
            Whether to calculate betti numbers for maxima or for minima

        """

        if use_minima:
            extrema_groups = self.minima_betti_groups
            base_extrema = self.minima_vox

        else:
            extrema_groups = self.maxima_betti_groups
            base_extrema = self.maxima_vox

        extrema_base_vals = self.reference_grid.total[
            base_extrema[:, 0], base_extrema[:, 1], base_extrema[:, 2]
        ]
        from numba.typed import List as NumbaList

        typed_groups = NumbaList()
        for g in extrema_groups:
            typed_groups.append(g)
        extrema_betti_numbers, extrema_betti_vals = get_all_betti_numbers_scanning(
            typed_groups,
            extrema_base_vals,
            self.reference_grid.total,
            use_minima=use_minima,
        )

        if use_minima:
            self._minima_betti_cutoffs = extrema_betti_vals
            self._minima_betti_numbers = extrema_betti_numbers
        else:
            self._maxima_betti_cutoffs = extrema_betti_vals
            self._maxima_betti_numbers = extrema_betti_numbers

    def _get_atom_surface_distances(self):
        """
        Calculates the distance from each atom to the nearest surface. This is
        automatically called during the atom assignment and generally should
        not be called manually.

        """
        self._atom_min_surface_distances, self._atom_avg_surface_distances = (
            get_min_avg_surface_dists(
                labels=self.atom_labels,
                frac_coords=self.structure.frac_coords,
                edge_mask=self.atom_edges,
                matrix=self.reference_grid.matrix,
                max_value=np.max(self.structure.lattice.abc) * 2,
            )
        )

    def _get_basin_surface_distances(self):
        """
        Calculates the distance from each basin maxima to the nearest surface.
        This is automatically called during the atom assignment and generally
        should not be called manually.

        """
        # get the minimum distances
        (
            self._basin_min_surface_distances,
            self._basin_avg_surface_distances,
        ) = get_min_avg_surface_dists(
            labels=self.maxima_basin_labels,
            frac_coords=self.maxima_frac,
            edge_mask=self.basin_edges,
            matrix=self.reference_grid.matrix,
            max_value=np.max(self.structure.lattice.abc) * 2,
        )

    ###########################################################################
    # Write Methods
    ###########################################################################

    def write_basin_volumes(
        self,
        basin_indices: NDArray[int],
        **kwargs,
    ):
        """
        Writes bader basins to vasp-like files. Points belonging to the basin
        will have values from the charge or reference grid, and all other points
        will be 0.

        Parameters
        ----------
        basin_indices : NDArray
            The list of basin indices to write

        """
        for basin in basin_indices:
            # get a mask everywhere but the requested basin
            mask = self.maxima_basin_labels == basin
            kwargs["suffix"] = f"_b{basin}"

            self._write_volume(volume_mask=mask, **kwargs)

    def write_all_basin_volumes(
        self,
        basin_tol: float = 1e-03,
        **kwargs,
    ):
        """
        Writes all bader basins to vasp-like files. Points belonging to the basin
        will have values from the charge or reference grid, and all other points
        will be 0.

        Parameters
        ----------
        basin_tol : float, optional
            The total charge value below which a basin will not be considered written

        """
        basin_indices = np.where(self.basin_charges > basin_tol)[0]
        self.write_basin_volumes(
            basin_indices=basin_indices,
            **kwargs,
        )

    def write_basin_volumes_sum(
        self,
        basin_indices: NDArray[int],
        **kwargs,
    ):
        """
        Writes the union of the provided bader basins to vasp-like files.
        Points belonging to the basins will have values from the charge or
        reference grid, and all other points will be 0.

        Parameters
        ----------
        basin_indices : NDArray
            The list of basin indices to sum and write

        """
        # create a mask including each of the requested basins
        mask = np.isin(self.maxima_basin_labels, basin_indices)
        # write
        kwargs["suffix"] = "_bsum"
        self._write_volume(volume_mask=mask, **kwargs)

    def write_atom_volumes(
        self,
        atom_indices: NDArray,
        **kwargs,
    ):
        """
        Writes atomic basins to vasp-like files. Points belonging to the atom
        will have values from the charge or reference grid, and all other points
        will be 0.

        Parameters
        ----------
        atom_indices : NDArray
            The list of atom indices to write

        """

        for atom_index in atom_indices:
            # get a mask at the requested atoms
            mask = self.atom_labels == atom_index
            kwargs["suffix"] = f"_a{atom_index}"
            self._write_volume(volume_mask=mask, **kwargs)

    def write_all_atom_volumes(
        self,
        **kwargs,
    ):
        """
        Writes all atomic basins to vasp-like files. Points belonging to the atom
        will have values from the charge or reference grid, and all other points
        will be 0.

        """
        atom_indices = np.array(range(len(self.structure)))
        self.write_atom_volumes(
            atom_indices=atom_indices,
            **kwargs,
        )

    def write_atom_volumes_sum(
        self,
        atom_indices: NDArray,
        **kwargs,
    ):
        """
        Writes the union of the provided atom basins to vasp-like files.
        Points belonging to the atoms will have values from the charge or
        reference grid, and all other points will be 0.

        Parameters
        ----------
        atom_indices : NDArray
            The list of atom indices to sum and write

        """

        mask = np.isin(self.atom_labels, atom_indices)
        # write
        kwargs["suffix"] = "_asum"
        self._write_volume(volume_mask=mask, **kwargs)

    def write_species_volume(
        self,
        species: str,
        **kwargs,
    ):
        """
        Writes the charge density or reference file for all atoms of the given
        species to a single file.

        Parameters
        ----------
        species : str, optional
            The species to write.

        """

        # add dummy atoms if desired
        indices = self.structure.indices_from_symbol(species)

        # Get mask where the grid belongs to requested species
        mask = np.isin(self.atom_labels, indices)
        kwargs["suffix"] = f"_{species}"
        self._write_volume(volume_mask=mask, **kwargs)

    def get_atom_results_dataframe(self) -> "pd.DataFrame":
        """
        Collects a summary of results for the atoms in a pandas DataFrame.

        Returns
        -------
        atoms_df : pd.DataFrame
            A table summarizing the atomic basins.

        """
        import pandas as pd

        atom_frac_coords = self.structure.frac_coords
        return pd.DataFrame(
            {
                "label": self.structure.labels,
                "x": atom_frac_coords[:, 0],
                "y": atom_frac_coords[:, 1],
                "z": atom_frac_coords[:, 2],
                "charge": self.atom_charges,
                "volume": self.atom_volumes,
                "surface_dist": self.atom_min_surface_distances,
            }
        )

    def get_basin_results_dataframe(self, basin_tol: float) -> "pd.DataFrame":
        """
        Collects a summary of results for the basins in a pandas DataFrame.

        Returns
        -------
        basin_df : pd.DataFrame
            A table summarizing the basins.
        basin_tol : float, optional
            The total charge value below which a basin will not be considered significant.

        """
        import pandas as pd

        subset = self.basin_charges > basin_tol
        basin_frac_coords = self.maxima_frac[subset]
        return pd.DataFrame(
            {
                "atoms": np.array(self.structure.labels)[self.basin_atoms[subset]],
                "x": basin_frac_coords[:, 0],
                "y": basin_frac_coords[:, 1],
                "z": basin_frac_coords[:, 2],
                "charge": self.basin_charges[subset],
                "volume": self.basin_volumes[subset],
                "surface_dist": self.basin_min_surface_distances[subset],
                "atom_dist": self.basin_atom_dists[subset],
            }
        )

    def write_atom_tsv(self, filepath: Path | str = "bader_atoms.tsv"):
        """
        Writes a summary of atom results to .tsv files.
        """
        filepath = Path(filepath)
        logging.info(f"Writing Atom Summary to {filepath}")
        atom_frac_coords = self.structure.frac_coords
        columns = ["label", "x", "y", "z", "charge", "volume", "surface_dist"]
        rows = [
            [
                str(label),
                f"{atom_frac_coords[i, 0]:.5f}",
                f"{atom_frac_coords[i, 1]:.5f}",
                f"{atom_frac_coords[i, 2]:.5f}",
                f"{self.atom_charges[i]:.5f}",
                f"{self.atom_volumes[i]:.5f}",
                f"{self.atom_min_surface_distances[i]:.5f}",
            ]
            for i, label in enumerate(self.structure.labels)
        ]
        footer = [
            f"Vacuum Charge:\t\t{self.vacuum_charge:.5f}",
            f"Vacuum Volume:\t\t{self.vacuum_volume:.5f}",
            f"Total Electrons:\t{self.total_electron_number:.5f}",
            f"Total Volume:\t{self.total_volume:.5f}",
        ]
        write_padded_tsv(filepath, columns, rows, footer_lines=footer)

    def write_basin_tsv(self, filepath: Path | str = "bader_basins.tsv"):
        """
        Writes a summary of basin results to .tsv files.
        """
        filepath = Path(filepath)
        logging.info(f"Writing Basin Summary to {filepath}")
        subset = np.flatnonzero(self.basin_charges > 0.01)
        labels = self.structure.labels
        basin_frac_coords = self.maxima_frac
        columns = [
            "atoms",
            "x",
            "y",
            "z",
            "charge",
            "volume",
            "surface_dist",
            "atom_dist",
        ]
        rows = [
            [
                str(labels[self.basin_atoms[idx]]),
                f"{basin_frac_coords[idx, 0]:.5f}",
                f"{basin_frac_coords[idx, 1]:.5f}",
                f"{basin_frac_coords[idx, 2]:.5f}",
                f"{self.basin_charges[idx]:.5f}",
                f"{self.basin_volumes[idx]:.5f}",
                f"{self.basin_min_surface_distances[idx]:.5f}",
                f"{self.basin_atom_dists[idx]:.5f}",
            ]
            for idx in subset
        ]
        write_padded_tsv(filepath, columns, rows)

    def to_dict(
        self, include_minima: bool = False, serializable: bool = False, **kwargs
    ) -> dict:
        """
        Converts the Bader object to a dictionary.
        """
        results = super().to_dict(serializable=serializable, **kwargs)
        if include_minima:
            results["minima_results"] = self._to_dict(
                self._minima_results, serializable=serializable
            )
            results["saddle_results"] = self._to_dict(
                self._saddle_results, serializable=serializable
            )
        return results
