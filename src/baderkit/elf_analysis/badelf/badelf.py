# -*- coding: utf-8 -*-

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from baderkit.bader import Bader
from baderkit.elf_analysis.base_elf_analysis import BaseElfAnalysis
from baderkit.elf_analysis.elf_labeler.elf_labeler import ElfLabeler
from baderkit.elf_analysis.elf_labeler.enum_and_styling import FeatureType
from baderkit.elf_analysis.elf_radii.elf_radii import ElfRadii
from baderkit.global_numba.basins import (
    get_edges,
    get_min_avg_surface_dists,
)
from baderkit.global_numba.voronoi import get_cell_wrapped_voronoi
from baderkit.toolkit import Grid, Structure
from baderkit.toolkit.formats import write_padded_tsv

from .badelf_numba import get_badelf_assignments, get_elf_dimensionality_numba
from .methods import BadelfMethod

if TYPE_CHECKING:
    import pandas as pd

Self = TypeVar("Self", bound="Badelf")


# TODO: Include atom images


class Badelf(BaseElfAnalysis):

    spin_system = "total"

    _method_kwargs = [
        "partition_method",
    ]

    _atom_results = [
        "atom_charges",
        "atom_volumes",
        "oxidation_states",
        "species",
        "min_surface_distances",
        "avg_surface_distances",
        "maxima_elf_values",
        "total_electron_number",
    ]

    _nna_results = [
        "nna_dimensionality",
        "all_nna_dims",
        "all_nna_dim_cutoffs",
        "num_nnas",
        "nna_formula",
        "nnas_per_formula",
        "nnas_per_reduced_formula",
        "nna_structure",
    ]

    _nonsummary_results = [
        "partitioning_planes",
        "atom_labels",
        "elf_radii",
        "labeler",
        "bader",
    ]

    _reset_props = _atom_results + _nna_results + _nonsummary_results

    _summary_props = [
        "atom_results",
        "nna_results",
    ]

    _sub_methods = ["elf_radii", "labeler"]

    def __init__(
        self,
        reference_grid: Grid,
        charge_grid: Grid,
        total_charge_grid: Grid = None,
        partition_method: str | BadelfMethod = BadelfMethod.default,
        shared_feature_splitting_method: Literal[
            "weighted_dist", "pauling", "equal", "dist", "nearest"
        ] = "weighted_dist",
        **kwargs,
    ):
        """
        Class for performing charge analysis using the electron localization function
        (ELF). For information on specific methods, see our [docs](https://sweav02.github.io/baderkit/).

        This class is designed only for single spin or total spin charge densities
        and ELF. For spin-dependent systems, use the SpinBadelf class instead.

        Parameters
        ----------
        reference_grid : Grid
            A Grid like object used for partitioning the unit cell volume. Should
            contain the ELF, ELI-D, LOL, or something similar.
        charge_grid : Grid
            A Grid like object used for summing charge. Should contain the charge
            density.
        total_charge_grid : Grid
            A Grid like object used for locating the vacuum. Should be set when using
            pseudopotential codes such as VASP.
        partition_method : Literal["badelf", "voronelf", "zero-flux"], optional
            The method to use for partitioning nnas from the nearby
            atoms.
                'badelf' (default)
                    Separates nnas using zero-flux surfaces then uses
                    planes at atom radii to separate atoms. This may give more reasonable
                    results for atoms, particularly in ionic solids. Radii are
                    calculated directly from the ELF.
                'voronelf'
                    Separates both nnas and atoms using planes at atomic/nna
                    radii. This is not recommended for nnas that are not
                    spherical, but may provide better results for those that are.
                    Radii are calculated directly from the ELF.
                'zero-flux'
                    Separates nnas and atoms using zero-flux surface. This
                    is the most traditional ELF analysis, but may display some
                    bias towards atoms with higher ELF values. Results for nna
                    sites are identical to BadELF, and the method can be significantly
                    faster.
        shared_feature_splitting_method : Literal["pauling", "equal", "dist", "nearest"], optional
            The method of assigning charge from shared ELF features
            such as covalent or metallic bonds. This parameter is only used with the
            zero-flux method.
                'weighted_dist' (default)
                    Fraction increases with decreasing distance to each atom. The
                    fraction is further weighted by the radius of each atom
                    calculated from the ELF
                'pauling'
                    Distributes charge to neighboring atoms (calculated using CrystalNN)
                    based on the pualing electronegativity of each species normalized
                    such that their sum is equal to 1. If no EN is found for the
                    atom a default of 2.2 is used (including for nnas).
                'equal'
                    Charge is distributed equaly to each neighboring atom/nna
                    (calculated using CrystalNN)
                'dist'
                    Charge is distributed such that more charge is given to the
                    closest atoms. Portions are determined by normalizing the sum
                    of (1/dist) to each neighboring atom.
                'nearest'
                    Gives all charge to the nearest atom or nna site.
        kwargs : dict, optional
            Any keywords to feed to the ElfRadii/ElfLabeler classes
        """

        # ensure the method is valid
        valid_methods = [m.value for m in BadelfMethod]
        if isinstance(partition_method, BadelfMethod):
            self._partition_method = partition_method
        elif partition_method in valid_methods:
            self._partition_method = BadelfMethod(partition_method)
        else:
            raise ValueError(
                f"Invalid method '{partition_method}'. Available options are: {valid_methods}"
            )

        self._shared_feature_splitting_method = shared_feature_splitting_method
        self._kwargs = kwargs

        super().__init__(
            charge_grid=charge_grid,
            total_charge_grid=total_charge_grid,
            reference_grid=reference_grid,
            **kwargs,
        )

    ###########################################################################
    # Settings
    ###########################################################################

    @property
    def partition_method(self) -> str:
        """

        Returns
        -------
        str
            The method to use for partitioning nnas from the nearby
            atoms.
                'badelf'
                    Separates nnas using zero-flux surfaces then uses
                    planes at atom radii to separate atoms. This may give more reasonable
                    results for atoms, particularly in ionic solids. Radii are
                    calculated directly from the ELF.
                'voronelf'
                    Separates both nnas and atoms using planes at atomic/nna
                    radii. This is not recommended for nnas that are not
                    spherical, but may provide better results for those that are.
                    Radii are calculated directly from the ELF.
                'zero-flux'
                    Separates nnas and atoms using zero-flux surface. This
                    is the most traditional ELF analysis, but may display some
                    bias towards atoms with higher ELF values. Results for nna
                    sites are identical to BadELF, and the method can be significantly
                    faster.

        """
        return self._partition_method

    @partition_method.setter
    def partition_method(self, value: str | BadelfMethod):
        valid_methods = [m.value for m in BadelfMethod]
        old_method = self._partition_method
        if isinstance(value, BadelfMethod):
            self._partition_method = value
        elif value in BadelfMethod:
            self._partition_method = BadelfMethod(value)
        else:
            raise ValueError(
                f"Invalid method '{value}'. Available options are: {valid_methods}"
            )
        # Preserve expensive cached QTAIM/ELF Bader and Labeler results when
        # only the partitioning method changes.
        exclude = ["_bader", "_labeler"]
        if (old_method == "badelf") == (self._partition_method == "badelf"):
            exclude.append("_elf_radii")
        self._reset_properties(exclude_properties=[p.lstrip("_") for p in exclude])

    @property
    def shared_feature_splitting_method(self) -> str:
        """

        Returns
        -------
        str
            The method of assigning charge from shared ELF features
            such as covalent or metallic bonds. This parameter is only used with the
            zero-flux method.
                'weighted_dist' (default)
                    Fraction increases with decreasing distance to each atom. The
                    fraction is further weighted by the radius of each atom
                    calculated from the ELF
                'pauling'
                    Distributes charge to neighboring atoms (calculated using CrystalNN)
                    based on the pualing electronegativity of each species normalized
                    such that their sum is equal to 1. If no EN is found for the
                    atom a default of 2.2 is used (including for nnas).
                'equal'
                    Charge is distributed equaly to each neighboring atom/nna
                    (calculated using CrystalNN)
                'dist'
                    Charge is distributed such that more charge is given to the
                    closest atoms. Portions are determined by normalizing the sum
                    of (1/dist) to each neighboring atom.
                'nearest'
                    Gives all charge to the nearest atom or nna site.


        """
        return self._shared_feature_splitting_method

    @shared_feature_splitting_method.setter
    def shared_feature_splitting_method(self, value: str):
        self._shared_feature_splitting_method = value
        self._reset_properties()

    ###########################################################################
    # Convenience Properites
    ###########################################################################

    @property
    def bader(self) -> Bader:
        """

        Returns
        -------
        Bader
            The Bader class used to partition the ELF.

        """
        if self._bader is None:
            self._bader = self.labeler.elf_bader
        return self._bader

    @property
    def labeler(self) -> ElfLabeler:
        """

        Returns
        -------
        ElfLabeler
            The ElfLabeler class used to locate non-nuclear attractors.

        """
        if self._labeler is None:
            self._labeler = self.elf_radii.labeler
        return self._labeler

    @property
    def elf_radii(self) -> ElfRadii:
        """

        Returns
        -------
        ElfRadii
            The ElfRadii class used to calculate radii in the system.

        """
        if self._elf_radii is None:
            if self.partition_method == "badelf":
                include_nnas = False
            else:
                include_nnas = True

            self._elf_radii = ElfRadii(
                charge_grid=self.charge_grid,
                total_charge_grid=self.total_charge_grid,
                reference_grid=self.reference_grid,
                include_nnas=include_nnas,
                **self._kwargs,
            )
        return self._elf_radii

    @property
    def nna_structure(self) -> Structure:
        """

        Returns
        -------
        Structure
            The original structure of the system with dummy atoms representing
            non-nuclear attractors appended at the end. Useful when anlyzing
            electride systems for example.

        """
        return self.labeler.nna_structure

    @property
    def num_nnas(self) -> int:
        """

        Returns
        -------
        int
            The number of nna sites (nna maxima) present in the system.

        """
        return self.labeler.num_nnas

    @property
    def species(self) -> list[str]:
        """

        Returns
        -------
        list[str]
            The species of each atom/dummy atom in the nna structure. Covalent
            and metallic features are not included.

        """
        return self.labeler.species

    ###########################################################################
    # Properties
    ###########################################################################

    @property
    def atom_charges(self) -> NDArray:
        """

        Returns
        -------
        NDArray
            The charge associated with each atom and nna site in the system.

        """
        if self._atom_charges is None:
            self._get_voxel_assignments()
        return self._atom_charges.round(10)

    @property
    def atom_volumes(self) -> NDArray:
        """

        Returns
        -------
        NDArray
            The volume associated with each atom and nna site in the system.

        """
        if self._atom_volumes is None:
            self._get_voxel_assignments()
        return self._atom_volumes.round(10)

    @property
    def maxima_elf_values(self) -> NDArray:
        """

        Returns
        -------
        NDArray
            The maximum ELF value for each atom and nna in the system.

        """
        if self._maxima_elf_values is None:
            mapping = self.elf_radii.label_atom_map
            basin_types = self.labeler.basin_types
            max_vals = self.bader.maxima_ref_values
            final_vals = np.zeros(len(self.nna_structure), dtype=np.float64)
            total_nnas = 0
            for i in range(len(max_vals)):
                if basin_types[i] == FeatureType.nna.value:
                    atom = total_nnas + len(self.structure)
                    total_nnas += 1
                else:
                    atom = mapping[i]
                if max_vals[i] > final_vals[atom]:
                    final_vals[atom] = max_vals[i]
            self._maxima_elf_values = final_vals

        return self._maxima_elf_values

    @property
    def partitioning_planes(self) -> tuple | None:
        """

        Returns
        -------
        tuple | None
            The partitioning planes for each site in the structure as a tuple of
            arrays. The first array is the site the plane belongs to, the second
            is a point on the plane, and the third is the vector normal to the plane.
            None if the zero-flux method is selected.

        """

        if self.partition_method == "zero-flux":
            return None, None, None

        if self._partitioning_planes is None:
            # logging.info("Finding partitioning planes")

            # get bonding information
            site_indices = self.elf_radii.site_indices
            # neigh_indices = bond_pairs[:,1]
            plane_points, plane_vectors = self.elf_radii.voronoi_planes

            # we want to transform our planes to the 26 nearest neighbor cells
            # to ensure that we cover our unit cell.
            # For speed, we can remove planes that contain the entire unit cell
            # and we can remove a full set of planes if none of them contain any
            # part of the unit cell.
            # Finally, we can sort each plane by how much of the unit cell it slices
            # such that planes that are likely to reject a grid point come first

            # first we get wrapped planes
            (
                site_indices,
                transforms,
                plane_points,
                plane_vectors,
                plane_atom_volumes,
            ) = get_cell_wrapped_voronoi(
                site_indices=site_indices,
                plane_points=plane_points,
                plane_vectors=plane_vectors,
            )

            # sort planes by site, transform, and volume.
            combined_sort = np.column_stack(
                (plane_atom_volumes, transforms, site_indices)
            )
            sorted_indices = np.lexsort(combined_sort.T)
            site_indices = site_indices[sorted_indices]
            transforms = transforms[sorted_indices]
            plane_points = plane_points[sorted_indices]
            plane_vectors = plane_vectors[sorted_indices]
            plane_atom_volumes = plane_atom_volumes[sorted_indices]

            # get plane equations in cartesian coordinates
            plane_vectors = self.reference_grid.frac_to_cart(plane_vectors)
            plane_points = self.reference_grid.frac_to_cart(plane_points)

            # normalize vectors
            plane_vectors = (plane_vectors.T / np.linalg.norm(plane_vectors, axis=1)).T

            # calculate plane equations
            b = -np.einsum("ij,ij->i", plane_vectors, plane_points)

            plane_equations = np.column_stack((plane_vectors, b))

            self._partitioning_planes = (
                site_indices,
                transforms,
                plane_equations,
            )
        return self._partitioning_planes

    @property
    def atom_labels(self) -> NDArray:
        """

        Returns
        -------
        NDArray
            A 3D array with the same shape as the charge grid indicating
            which atom/nna each grid point is assigned to.

        """
        if self._atom_labels is None:
            self._get_voxel_assignments()
        return self._atom_labels

    @property
    def all_nna_dims(self) -> list | None:
        """

        Returns
        -------
        list
            The possible dimensions the nna takes on from an ELF value of
            0 to 1. If no nnas are present the value will be None.

        """
        if self._all_nna_dims is None:
            self._get_nna_dimensionality()
        # if there are no nnas we want to return None, but we don't want
        # to rerun the search each time. I mark the dims as -1 to avoid this
        if self._all_nna_dims == -1:
            return None
        return self._all_nna_dims

    @property
    def all_nna_dim_cutoffs(self) -> list:
        """

        Returns
        -------
        list
            The highest ELF value where each dimensionality in the "all_nna_dims"
            property exists.

        """
        if self._all_nna_dim_cutoffs is None:
            self._get_nna_dimensionality()
        if self._all_nna_dim_cutoffs == -1:
            return None
        return self._all_nna_dim_cutoffs

    @property
    def nna_dimensionality(self) -> int:
        """

        Returns
        -------
        int
            The dimensionality of the nna volume at a value of 0 ELF.

        """
        if self._nna_dimensionality is None and self.all_nna_dims is not None:
            self._nna_dimensionality = self.all_nna_dims[0]

        return self._nna_dimensionality

    @property
    def oxidation_states(self) -> NDArray[np.float64]:

        if not self.valence_counts:
            return None
        if self._oxidation_states is None:
            oxi_state_data = []
            for site, site_charge in zip(self.nna_structure, self.atom_charges):
                element_str = site.specie.symbol
                oxi_state = self.valence_counts.get(element_str, 0.0) - site_charge
                oxi_state_data.append(oxi_state)
            self._oxidation_states = np.array(oxi_state_data)

        return self._oxidation_states

    @property
    def min_surface_distances(self) -> NDArray:
        """

        Returns
        -------
        NDArray
            The minimum distance from each atom or nna center to the partioning
            surface.

        """
        if self._min_surface_distances is None:
            self._get_min_avg_surface_dists()
        return self._min_surface_distances.round(10)

    @property
    def avg_surface_distances(self) -> NDArray:
        """

        Returns
        -------
        NDArray
            The average distance from each atom or nna center to the partitioning
            surface.

        """
        if self._avg_surface_distances is None:
            self._get_min_avg_surface_dists()
        return self._avg_surface_distances.round(10)

    @property
    def nnas_per_formula(self) -> float:
        """

        Returns
        -------
        float
            The number of nna electrons for the full structure formula.

        """
        return self.labeler.nnas_per_formula

    @property
    def nnas_per_reduced_formula(self) -> float:
        """

        Returns
        -------
        float
            The number of electrons in the reduced formula of the structure.

        """
        return self.labeler.nnas_per_reduced_formula

    @property
    def nna_formula(self) -> str:
        """

        Returns
        -------
        str
            A string representation of the nna formula, rounding partial charge
            to the nearest integer.

        """
        return f"{self.structure.formula} e{round(self.nnas_per_formula)}"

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
    # methods
    ###########################################################################

    @staticmethod
    def all_methods() -> list[str]:
        """

        Returns
        -------
        list[str]
            A list of the available methods.

        """

        return [i.value for i in BadelfMethod]

    def _get_voxel_assignments(self) -> None:
        """

        Returns
        -------
        None
            Gets a dataframe of voxel assignments. The dataframe has columns
            [x, y, z, charge, sites].

        """
        # make sure we've run our partitioning (for logging clarity)
        (
            site_indices,
            site_transforms,
            plane_equations,
        ) = self.partitioning_planes

        logging.info("Beginning voxel assignment")

        if self.partition_method == "zero-flux":
            # we are done here and can assign charges/volumes immediately
            (
                atom_labels,
                atom_images,
                atom_charges,
                atom_volumes,
                basin_atoms,
                basin_atom_dists,
            ) = self.bader.assign_basins_to_structure(self.nna_structure)
            self._atom_labels = atom_labels
            self._atom_images = atom_images
            self._atom_charges = atom_charges
            self._atom_volumes = atom_volumes

        else:
            # get bader basin labels
            basin_labels = self.bader.maxima_basin_labels
            num_basins = len(self.labeler.maxima_frac)
            structure_len = len(self.labeler.nna_structure)
            # get vacuum
            vacuum = basin_labels == num_basins
            # initialize badelf labels
            labels = np.full(
                basin_labels.shape, structure_len, dtype=basin_labels.dtype
            )

            # create a mask at nna indices
            if self.partition_method == "badelf":
                # create map from basin index to nna structure index
                nna_indices = self.labeler.nna_indices
                label_map = np.empty(len(self.labeler.maxima_frac), dtype=np.int64)
                label_map[nna_indices] = np.arange(len(nna_indices)) + len(
                    self.structure
                )

                # get labels at electride sites via 1D LUT (avoids full-grid np.isin)
                electride_lut = np.zeros(num_basins + 1, dtype=np.bool_)
                electride_lut[nna_indices] = True
                electride_mask = electride_lut[basin_labels]
                labels[electride_mask] = label_map[basin_labels[electride_mask]]
            else:
                electride_mask = np.zeros(labels.shape, dtype=np.bool_)

            # get mask to ignore
            exclude_mask = vacuum | electride_mask

            # calculate the maximum distance in fractional coords from the center of
            # a voxel to its edges
            voxel_dist = self.reference_grid.max_point_dist + 1e-12

            # get the transforms within a set radius
            min_radius = voxel_dist * 2
            max_radius = (np.array(self.structure.lattice.abc) / 2).min()
            max_radius = min(max_radius, 3.0)  # cap radius for large cells
            sphere_transforms, transform_dists = (
                self.reference_grid.get_radial_neighbor_transforms(r=max_radius)
            )
            valid_mask = transform_dists >= min_radius
            sphere_transforms = sphere_transforms[np.where(valid_mask)[0]]
            transform_dists = transform_dists[valid_mask]

            # get the indices at which new transform dists occur
            transform_breaks = np.where(transform_dists[:-1] != transform_dists[1:])[0]

            # Now calculate labels, charges, and volumes assigned to each feature
            labels, charges, volumes = get_badelf_assignments(
                data=self.charge_grid.total,
                labels=labels,
                site_indices=site_indices,
                site_transforms=site_transforms,
                plane_equations=plane_equations,
                exclude_mask=exclude_mask,
                min_plane_dist=voxel_dist,
                lattice_matrix=self.reference_grid.matrix,
                sphere_transforms=sphere_transforms,
                transform_dists=transform_dists,
                transform_breaks=transform_breaks,
                max_val=structure_len,
            )

            # convert charges/volumes to correct units
            charges /= self.charge_grid.ngridpts
            volumes = volumes * self.structure.volume / self.charge_grid.ngridpts

            # write feature charges/volumes
            self._atom_labels = labels
            self._atom_charges = charges
            self._atom_volumes = volumes

        logging.info("Finished voxel assignment")

    def _get_ELF_dimensionality(
        self,
        nna_mask: NDArray,
        cutoff: float,
    ) -> int:
        feature_indices = self.labeler.nna_structure.frac_coords[len(self.structure) :]
        feature_indices = np.ascontiguousarray(
            np.round(self.charge_grid.frac_to_grid(feature_indices)).astype(np.int32)
            % self.reference_grid.shape
        )
        return int(
            get_elf_dimensionality_numba(
                elf_data=self.reference_grid.total,
                nna_mask=nna_mask,
                feature_indices=feature_indices,
                cutoff=float(cutoff),
            )
        )

    def _get_nna_dimensionality(self) -> None:
        """

        Gets the nna dimensionalities and range of ELF values that they
        exist at.

        """
        # TODO: This whole method should probably be rewritten in Numba
        # If we have no nnas theres no reason to continue so we stop here
        logging.info("Finding nna dimensionality cutoffs")
        if self.num_nnas == 0:
            self._all_nna_dims = -1
            self._all_nna_dim_cutoffs = -1
            return

        # Create a mask at nnas using 1D LUT
        nna_start = len(self.structure)
        nna_end = len(self.labeler.nna_structure)
        nna_mask = (self.atom_labels >= nna_start) & (self.atom_labels < nna_end)

        #######################################################################
        # This section scans across different cutoffs to determine what dimensionalities
        # exist in the nna ELF
        #######################################################################
        logging.info("Calculating dimensionality at 0 ELF")
        highest_dimension = self._get_ELF_dimensionality(nna_mask, 0)
        dimensions = [i for i in range(0, highest_dimension)]
        dimensions.reverse()
        logging.info(f"Max nna dimensionality: {highest_dimension}")
        # Create lists for the refined dimensions
        final_dimensions = [highest_dimension]
        final_connections = [0]
        amounts_to_change = []
        # We refine by guessing the cutoff is 0.5 then increasing or decreasing by
        # 0.25, then 0.125 etc. down to 0.000015259.
        for i in range(1, 16):
            amounts_to_change.append(1 / (2 ** (i + 1)))
        for dimension in dimensions:
            guess = 0.5
            # assume this dimension is not found
            found_dimension = False
            logging.info(f"Refining cutoff for dimension {dimension}")
            for i in amounts_to_change:
                # check what our current dimension is. If we are at a higher dimension
                # we need to raise the cutoff. If we are at a lower dimension or at
                # the dimension we need to lower it
                current_dimension = self._get_ELF_dimensionality(nna_mask, guess)
                if current_dimension > dimension:
                    guess += i
                elif current_dimension < dimension:
                    guess -= i
                elif current_dimension == dimension:
                    # We have found the dimension so we add it to our lists.
                    guess -= i
                    found_dimension = True
            if found_dimension:
                final_connections.append(round(guess, 4))
                final_dimensions.append(dimension)
        self._all_nna_dims = final_dimensions
        self._all_nna_dim_cutoffs = final_connections

    def _get_min_avg_surface_dists(self) -> None:
        """

        Calculates the minimum and average distance from each atom and nna
        to the partitioning surface.

        """

        neigh_transforms, _ = self.charge_grid.point_neighbor_transforms
        edges = get_edges(
            labeled_array=self.atom_labels,
            neighbor_transforms=neigh_transforms,
            vacuum_label=-1,
        )

        self._min_surface_distances, self._avg_surface_distances = (
            get_min_avg_surface_dists(
                labels=self.atom_labels,
                frac_coords=self.labeler.nna_structure.frac_coords,
                edge_mask=edges,
                matrix=self.charge_grid.matrix,
                max_value=np.max(self.structure.lattice.abc) * 2,
            )
        )

    ###########################################################################
    # Write Methods
    ###########################################################################

    def write_atom_volumes(
        self,
        atom_indices: NDArray,
        filename: str | Path = "ELFCAR",
        write_grid: str = "reference_grid",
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
            call_kwargs = dict(kwargs)
            call_kwargs.setdefault("suffix", f"_a{atom_index}")
            self._write_volume(
                volume_mask=mask,
                write_grid=write_grid,
                filename=filename,
                **call_kwargs,
            )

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
        filename: str | Path = "ELFCAR",
        write_grid: str = "reference_grid",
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
        if not "suffix" in kwargs.keys():
            kwargs["suffix"] = "_asum"
        self._write_volume(
            volume_mask=mask, write_grid=write_grid, filename=filename, **kwargs
        )

    def write_species_volume(
        self,
        species: str,
        filename: str | Path = "ELFCAR",
        write_grid: str = "reference_grid",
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
        if not "suffix" in kwargs.keys():
            kwargs["suffix"] = f"_{species}"
        self._write_volume(
            volume_mask=mask, write_grid=write_grid, filename=filename, **kwargs
        )

    def get_atom_results_dataframe(self) -> "pd.DataFrame":
        """
        Collects a summary of results for the atoms in a pandas DataFrame.

        Returns
        -------
        atoms_df : pd.DataFrame
            A table summarizing the atomic basins.

        """
        import pandas as pd

        atom_frac_coords = self.nna_structure.frac_coords
        return pd.DataFrame(
            {
                "label": self.nna_structure.labels,
                "x": atom_frac_coords[:, 0],
                "y": atom_frac_coords[:, 1],
                "z": atom_frac_coords[:, 2],
                "charge": self.atom_charges,
                "volume": self.atom_volumes,
                "surface_dist": self.min_surface_distances,
            }
        )

    def write_atom_tsv(self, filepath: Path | str = "badelf_atoms.tsv"):
        """
        Writes a summary of atom results to .tsv files.
        """
        filepath = Path(filepath)
        logging.info(f"Writing Atom Summary to {filepath}")
        atom_frac_coords = self.nna_structure.frac_coords
        columns = ["label", "x", "y", "z", "charge", "volume", "surface_dist"]
        rows = [
            [
                str(label),
                f"{atom_frac_coords[i, 0]:.5f}",
                f"{atom_frac_coords[i, 1]:.5f}",
                f"{atom_frac_coords[i, 2]:.5f}",
                f"{self.atom_charges[i]:.5f}",
                f"{self.atom_volumes[i]:.5f}",
                f"{self.min_surface_distances[i]:.5f}",
            ]
            for i, label in enumerate(self.nna_structure.labels)
        ]
        footer = [
            f"Vacuum Charge:\t\t{self.vacuum_charge:.5f}",
            f"Vacuum Volume:\t\t{self.vacuum_volume:.5f}",
            f"Total Electrons:\t{self.total_electron_number:.5f}",
            f"Total Volume:\t{self.total_volume:.5f}",
        ]
        write_padded_tsv(filepath, columns, rows, footer_lines=footer)
