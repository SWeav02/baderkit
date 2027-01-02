# -*- coding: utf-8 -*-

from typing import TypeVar

import numpy as np
from networkx import MultiDiGraph
from numpy.typing import NDArray

from baderkit._base_analysis import BaseAnalysis
from baderkit.bader.bader import Bader
from baderkit.global_numba.basic import merge_frac_coords_weighted
from baderkit.global_numba.basins import get_manifold_labels, get_thin_basin_edges
from baderkit.global_numba.critical_points import (
    find_potential_saddle_points,
    get_saddle_connections,
    get_saddle_eigenvector,
    get_saddle_saddle_connections,
    refine_critical_points,
    remove_adjacent_saddles,
    trace_gradient_path,
    trace_saddle_saddle_path,
)
from baderkit.global_numba.persistence import remove_low_persistence_saddles
from baderkit.global_numba.transforms import INT_TO_IMAGE
from baderkit.toolkit import Grid

# This allows for Self typing and is compatible with python 3.10
Self = TypeVar("Self", bound="CriticalPoints")


class CriticalPoints(BaseAnalysis):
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
    vacuum_tol : float | bool, optional
        If a float is provided, this is the value below which a point will
        be considered part of the vacuum. If a bool is provided, no vacuum
        will be used on False, and the default tolerance (0.001) will be used on True.
    persistence_tol : float, optional
        It is common for false maxima to be found using only nearest neighbor
        points. To deal with this we combine pairs of basins that have low
        topological persistence.

        The persistence score is calculated as:

            score = dist * (lower_max - saddle_value) / higher_max

        where 'dist' is the cartesian distance between the maxima, lower_max
        is the value at the maximum with a lower value, saddle_value is the
        highest value at which there is a connection between the two maximas
        descending manifold (basin), and higher_max is the value at the maximum
        with a higher value. Any pairs that score below the tolerance will be
        combined. The default is 0.01.
    grid : Grid | Bader
        A Grid or Bader type object to perform the analysis on. If a Bader object
        is provided, the reference_grid will be used.

    """

    _method_kwargs = [
        "min_bond_angle",
    ]

    _minima_results = [
        "minima_frac",
        "minima_vox",
        "minima_cart",
        "minima_values",
        "minima_group_types",
    ]

    _saddle1_results = [
        "saddle1_frac",
        "saddle1_vox",
        "saddle1_cart",
        "saddle1_values",
        "saddle1_group_types",
    ]

    _saddle2_results = [
        "saddle2_frac",
        "saddle2_vox",
        "saddle2_cart",
        "saddle2_values",
        "saddle2_group_types",
    ]

    _maxima_results = [
        "maxima_frac",
        "maxima_vox",
        "maxima_cart",
        "maxima_values",
        "maxima_group_types",
    ]

    _connection_results = [
        "saddle1_minima_connections",
        "saddle2_maxima_connections",
        "saddle_saddle_connections",
    ]

    _nonsummary_results = [
        "minima_persistence_groups",
        "saddle1_persistence_groups",
        "saddle2_persistence_groups",
        "maxima_persistence_groups",
        "saddle1_raw_connections",
        "saddle2_raw_connections",
        "manifold_labels",
        "morse_graph",
    ]

    _reset_props = (
        _minima_results
        + _saddle1_results
        + _saddle2_results
        + _maxima_results
        + _connection_results
        + _nonsummary_results
    )

    _summary_props = [
        "minima_results",
        "saddle1_results",
        "saddle2_results",
        "maxima_results",
        "connection_results",
    ]

    _sub_methods = ["bader"]

    def __init__(
        self,
        charge_grid: Grid,
        reference_grid: Grid | None = None,
        total_charge_grid: Grid | None = None,
        **kwargs,
    ):

        bader = Bader(
            charge_grid=charge_grid,
            total_charge_grid=total_charge_grid,
            reference_grid=reference_grid,
            **kwargs,
        )
        self._bader = bader

        super().__init__(
            charge_grid=charge_grid,
            total_charge_grid=total_charge_grid,
            reference_grid=reference_grid,
            **kwargs,
        )

    @property
    def bader(self) -> Bader:
        return self._bader

    @property
    def manifold_labels(self) -> NDArray[np.uint8]:
        """

        Returns
        -------
        NDArray[np.uint8]
            A mask representing various types of overlaps of the stable/unstable
            3-manifolds of maxima/minima. The labels correspond to:

                0: minima
                1: 1-saddle
                2: 2-saddle
                3: maxima
                4: meeting of 2 minima manifolds (saddle-1 unstable manifold)
                5: meeting of 2 maxima manifolds (saddle-2 stable manifold)
                6: meeting of 2 minima manifolds and 2 maxima basins (1D connections between critical points)
                7: meeting of at least 3 minima manifold borders (saddle-2 unstable manifold)
                8: meeting of at least 3 maxima manifold borders (saddle-1 stable manifold)

                255: overlapping single maxima/minima 3-manifolds

        """
        if self._manifold_labels is None:
            from numba.typed import List as NumbaList

            neighbor_transforms, neighbor_dists, _, _ = (
                self.bader.reference_grid.point_neighbor_voronoi_transforms
            )

            max_groups_typed = NumbaList()
            for g in self.maxima_persistence_groups:
                max_groups_typed.append(np.ascontiguousarray(g, dtype=np.int64))
            min_groups_typed = NumbaList()
            for g in self.minima_persistence_groups:
                min_groups_typed.append(np.ascontiguousarray(g, dtype=np.int64))

            # neighbor_transforms, neighbor_dists = self.bader.reference_grid.point_neighbor_transforms
            self._manifold_labels = get_manifold_labels(
                maxima_labels=self.bader.maxima_basin_labels,
                maxima_images=self.bader.maxima_basin_images,
                maxima_groups=max_groups_typed,
                minima_labels=self.bader.minima_basin_labels,
                minima_images=self.bader.minima_basin_images,
                minima_groups=min_groups_typed,
                neighbor_transforms=neighbor_transforms,
                maxima_vacuum_label=len(self.bader.maxima_frac),
                minima_vacuum_label=len(self.bader.minima_frac),
            )

        return self._manifold_labels

    ####################################################################################################
    # Minima
    ####################################################################################################
    @property
    def minima_vox(self) -> NDArray:
        return self.bader.minima_vox

    @property
    def minima_frac(self) -> NDArray:
        return self.bader.minima_frac

    @property
    def minima_cart(self) -> NDArray:
        return self.bader.minima_cart

    @property
    def minima_values(self) -> NDArray:
        return self.bader.minima_ref_values

    @property
    def minima_group_types(self):
        if self._minima_group_types is None:
            self._get_extrema_persistence_groups()
        return self._minima_group_types

    @property
    def minima_persistence_groups(self):
        if self._minima_persistence_groups is None:
            self._get_extrema_persistence_groups()
        return self._minima_persistence_groups

    def _compute_refined_saddles(self, use_minima: bool) -> None:
        """
        Compute strict sub-voxel Newton-refined saddle points specifically for
        CriticalPoints & Morse manifold visualization without altering legacy
        Bader/ElfLabeler/BasinOverlap saddle results.
        """
        if use_minima:
            labels = self.bader.minima_basin_labels
            images = self.bader.minima_basin_images
            extrema_vox = self.bader.minima_vox
            saddle_morses = np.array((1, 21), dtype=np.int64)
            saddle_type = 1
        else:
            labels = self.bader.maxima_basin_labels
            images = self.bader.maxima_basin_images
            extrema_vox = self.bader.maxima_vox
            saddle_morses = np.array((2, 21), dtype=np.int64)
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
                self, f"_saddle{saddle_type}_cart", np.empty((0, 3), dtype=np.float64)
            )
            setattr(self, f"_saddle{saddle_type}_values", np.empty(0, dtype=np.float64))
            setattr(
                self,
                f"_saddle{saddle_type}_raw_connections",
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
        refined_coords, successes, _ = refine_critical_points(
            critical_coords=saddle_vox,
            data=self.reference_grid.total,
            matrix=self.reference_grid.matrix,
            target_indices=saddle_morses,
            max_change=1.5,
            max_iter=150,
            grad_tol=1e-4,
            h=0.25,
            eig_rel_tol=1e-3,
        )
        shape = self.reference_grid.shape
        if np.any(successes):
            refined_coords = refined_coords[successes]
            saddle_connections = saddle_connections[successes]
        else:
            refined_coords = np.empty((0, 3), dtype=np.float64)
            saddle_connections = np.empty((0, 4), dtype=np.int16)

        if len(refined_coords) > 0:
            refined_coords = np.mod(refined_coords, shape)
            important = remove_adjacent_saddles(
                refined_vox=refined_coords,
                shape=shape,
            )
            refined_coords = refined_coords[important]
            saddle_connections = saddle_connections[important]

            saddle_vox = np.round(refined_coords).astype(np.int64) % shape
            saddle_vox, unique_indices = np.unique(
                saddle_vox, axis=0, return_index=True
            )
            refined_coords = refined_coords[unique_indices]
            saddle_connections = saddle_connections[unique_indices]
        else:
            saddle_vox = np.empty((0, 3), dtype=np.int64)

        saddle_mask[:] = False
        if len(saddle_vox) > 0:
            saddle_mask[saddle_vox[:, 0], saddle_vox[:, 1], saddle_vox[:, 2]] = True
            important = remove_low_persistence_saddles(
                data=self.reference_grid.total,
                labels=labels,
                saddle_mask=saddle_mask,
                saddle_vox=saddle_vox,
                persistence_tol=self.bader.persistence_tol * 10,
                matrix=self.reference_grid.matrix,
                max_cart_offset=0.5,
                min_cart_offset=self.reference_grid.max_point_dist * 2,
                n_divide=3,
                use_minima=use_minima,
            )
            saddle_vox = saddle_vox[important]
            refined_coords = refined_coords[important]
            saddle_connections = saddle_connections[important]
            saddle_frac = np.mod(refined_coords, shape) / shape
            saddle_cart = self.reference_grid.frac_to_cart(saddle_frac)
            saddle_vals = self.reference_grid.values_at(saddle_frac, method="cubic")
        else:
            saddle_frac = np.empty((0, 3), dtype=np.float64)
            saddle_cart = np.empty((0, 3), dtype=np.float64)
            saddle_vals = np.empty(0, dtype=np.float64)

        setattr(self, f"_saddle{saddle_type}_vox", saddle_vox)
        setattr(self, f"_saddle{saddle_type}_frac", saddle_frac)
        setattr(self, f"_saddle{saddle_type}_cart", saddle_cart)
        setattr(self, f"_saddle{saddle_type}_values", saddle_vals)
        setattr(self, f"_saddle{saddle_type}_raw_connections", saddle_connections)

    ####################################################################################################
    # 1-Saddles
    ####################################################################################################
    @property
    def saddle1_vox(self) -> NDArray:
        if self._saddle1_vox is None:
            self._compute_refined_saddles(use_minima=True)
        return self._saddle1_vox

    @property
    def saddle1_frac(self) -> NDArray:
        if self._saddle1_frac is None:
            self._compute_refined_saddles(use_minima=True)
        return self._saddle1_frac

    @property
    def saddle1_cart(self) -> NDArray:
        if self._saddle1_cart is None:
            self._compute_refined_saddles(use_minima=True)
        return self._saddle1_cart

    @property
    def saddle1_values(self) -> NDArray:
        if self._saddle1_values is None:
            self._compute_refined_saddles(use_minima=True)
        return self._saddle1_values

    @property
    def saddle1_raw_connections(self) -> NDArray:
        if self._saddle1_raw_connections is None:
            self._compute_refined_saddles(use_minima=True)
        return self._saddle1_raw_connections

    @property
    def saddle1_group_types(self):
        if self._saddle1_group_types is None:
            self._saddle1_group_types = np.array(
                [0 for i in range(len(self.saddle1_frac))]
            )
        return self._saddle1_group_types

    @property
    def saddle1_persistence_groups(self):
        if self._saddle1_persistence_groups is None:
            self._saddle1_persistence_groups = [
                i.reshape((1, -1)) for i in self.saddle1_vox
            ]
        return self._saddle1_persistence_groups

    @property
    def saddle1_minima_connections(self):
        if self._saddle1_minima_connections is None:
            conns = self.saddle1_raw_connections
            saddle_indices = np.arange(len(conns))
            # get first part
            ext1 = conns[:, 0]
            images1 = conns[:, 2]

            ext2 = conns[:, 1]
            images2 = conns[:, 3]

            conns1 = np.column_stack((saddle_indices, ext1, images1))
            conns2 = np.column_stack((saddle_indices, ext2, images2))

            self._saddle1_minima_connections = np.append(conns1, conns2, axis=0)
        return self._saddle1_minima_connections

    ####################################################################################################
    # 2-Saddles
    ####################################################################################################

    @property
    def saddle2_vox(self) -> NDArray:
        if self._saddle2_vox is None:
            self._compute_refined_saddles(use_minima=False)
        return self._saddle2_vox

    @property
    def saddle2_frac(self) -> NDArray:
        if self._saddle2_frac is None:
            self._compute_refined_saddles(use_minima=False)
        return self._saddle2_frac

    @property
    def saddle2_cart(self) -> NDArray:
        if self._saddle2_cart is None:
            self._compute_refined_saddles(use_minima=False)
        return self._saddle2_cart

    @property
    def saddle2_values(self) -> NDArray:
        if self._saddle2_values is None:
            self._compute_refined_saddles(use_minima=False)
        return self._saddle2_values

    @property
    def saddle2_raw_connections(self) -> NDArray:
        if self._saddle2_raw_connections is None:
            self._compute_refined_saddles(use_minima=False)
        return self._saddle2_raw_connections

    @property
    def saddle2_group_types(self):
        if self._saddle2_group_types is None:
            self._saddle2_group_types = np.array(
                [0 for i in range(len(self.saddle2_frac))]
            )
        return self._saddle2_group_types

    @property
    def saddle2_persistence_groups(self):
        if self._saddle2_persistence_groups is None:
            self._saddle2_persistence_groups = [
                i.reshape((1, -1)) for i in self.saddle2_vox
            ]
        return self._saddle2_persistence_groups

    @property
    def saddle2_maxima_connections(self):
        if self._saddle2_maxima_connections is None:
            conns = self.saddle2_raw_connections
            saddle_indices = np.arange(len(conns))
            # get first part
            ext1 = conns[:, 0]
            images1 = conns[:, 2]

            ext2 = conns[:, 1]
            images2 = conns[:, 3]

            conns1 = np.column_stack((saddle_indices, ext1, images1))
            conns2 = np.column_stack((saddle_indices, ext2, images2))

            self._saddle2_maxima_connections = np.append(conns1, conns2, axis=0)
        return self._saddle2_maxima_connections

    @property
    def saddle_saddle_connections(self):
        if self._saddle_saddle_connections is None:
            self._get_saddle_saddle_connections()
        return self._saddle_saddle_connections

    ####################################################################################################
    # 2-Saddles
    ####################################################################################################

    @property
    def maxima_vox(self) -> NDArray:
        return self.bader.maxima_vox

    @property
    def maxima_frac(self) -> NDArray:
        return self.bader.maxima_frac

    @property
    def maxima_cart(self) -> NDArray:
        return self.bader.maxima_cart

    @property
    def maxima_values(self) -> NDArray:
        return self.bader.maxima_ref_values

    @property
    def maxima_persistence_groups(self):
        if self._maxima_persistence_groups is None:
            self._get_extrema_persistence_groups()
        return self._maxima_persistence_groups

    @property
    def maxima_group_types(self):
        if self._maxima_group_types is None:
            self._get_extrema_persistence_groups()
        return self._maxima_group_types

    @property
    def morse_graph(self) -> MultiDiGraph:
        if self._morse_graph is None:
            self._morse_graph = self._get_morse_graph()
        return self._morse_graph

    def _update_persistence_groups(
        self,
        groups,
        betti_numbers,
        base_extrema,
    ):

        # classify each group's type
        new_groups = []
        group_types = []

        for group, base_coord, betti in zip(groups, base_extrema, betti_numbers):

            rings = betti[1]
            holes = betti[2]
            # check for points
            if rings == 0 and holes == 0:
                group_type = 0
            # check for rings
            elif rings == 1 and holes == 0:
                group_type = 1
            # check for hollow cage
            elif rings == 0 and holes == 1:
                group_type = 2
            # other shapes (multiple rings, holes and rings) we will treat similar
            # to our standard cages, so we mark everything else this way
            else:
                group_type = 2

            # append our groups and types
            group_types.append(group_type)
            if group_type == 0:
                # only append the point
                new_groups.append(base_coord.reshape(1, -1))
            else:
                new_groups.append(group)

        return new_groups, group_types

    def _get_extrema_persistence_groups(self):

        maxima_betti = self.bader.maxima_betti_numbers
        minima_betti = self.bader.minima_betti_numbers
        maxima_groups = self.bader.maxima_betti_groups
        minima_groups = self.bader.minima_betti_groups

        maxima_vox = self.bader.maxima_vox
        minima_vox = self.bader.minima_vox

        new_maxima_groups, maxima_group_types = self._update_persistence_groups(
            maxima_groups, maxima_betti, maxima_vox
        )
        new_minima_groups, minima_group_types = self._update_persistence_groups(
            minima_groups,
            minima_betti,
            minima_vox,
        )
        self._maxima_persistence_groups = new_maxima_groups
        self._minima_persistence_groups = new_minima_groups
        self._maxima_group_types = maxima_group_types
        self._minima_group_types = minima_group_types

    def _get_saddle_saddle_connections(self):
        neighbor_transforms, _ = self.reference_grid.point_neighbor_transforms
        saddle_connections, saddle_conn_coords = get_saddle_saddle_connections(
            saddle1_coords=self.saddle1_vox,
            saddle2_coords=self.saddle2_vox,
            neighbor_transforms=neighbor_transforms,
            edge_mask=self.manifold_labels,
        )

        saddle_connections = np.array(saddle_connections, dtype=np.uint16)
        saddle_conn_coords = np.array(saddle_conn_coords, dtype=np.uint16)

        unique_connections, indices = np.unique(
            saddle_connections, axis=0, return_index=True
        )
        unique_connections = saddle_connections[indices]

        # Enforce monotonicity: 2-saddles must lie at or above 1-saddles
        if len(unique_connections) > 0:
            s1_vals = self.saddle1_values
            s2_vals = self.saddle2_values
            keep = [
                k
                for k, (s1, s2, _) in enumerate(unique_connections)
                if s1 < len(s1_vals)
                and s2 < len(s2_vals)
                and s2_vals[s2] >= s1_vals[s1] - 1e-4
            ]
            unique_connections = (
                unique_connections[keep] if keep else np.empty((0, 3), dtype=np.uint16)
            )

        self._saddle_saddle_connections = unique_connections

    @staticmethod
    def _align_frac_to_ref(frac: NDArray, ref_frac: NDArray) -> NDArray:
        f = np.asarray(frac, dtype=np.float64)
        r = np.asarray(ref_frac, dtype=np.float64)
        return r + ((f - r) - np.round(f - r))

    def _smooth_frac_path(self, path: NDArray, iterations: int = 3) -> NDArray:
        if len(path) < 3:
            return path
        pts = np.asarray(path, dtype=np.float64).copy()
        for _ in range(iterations):
            nxt = pts.copy()
            nxt[1:-1] = 0.5 * pts[1:-1] + 0.25 * (pts[:-2] + pts[2:])
            pts = nxt
        return pts

    def _get_morse_graph(self) -> MultiDiGraph:
        # get graph
        graph = MultiDiGraph()
        shape = np.asarray(self.reference_grid.shape, dtype=np.int64)
        data = np.ascontiguousarray(self.reference_grid.total, dtype=np.float64)

        # add each critical point
        for crit_type, crit_name in enumerate(
            ["minima", "saddle1", "saddle2", "maxima"]
        ):
            voxels = getattr(self, f"{crit_name}_vox")
            fracs = getattr(self, f"{crit_name}_frac")
            values = getattr(self, f"{crit_name}_values")
            groups = getattr(self, f"{crit_name}_persistence_groups")
            group_types = getattr(self, f"{crit_name}_group_types")

            for crit_idx, (vox, frac, val, group, group_type) in enumerate(
                zip(
                    voxels,
                    fracs,
                    values,
                    groups,
                    group_types,
                )
            ):
                # if we have a ring/cage, we want to get the average coords
                # so edges display reasonably well.
                if group_type != 0:
                    group_frac = group / shape
                    # adjust to be as close to each other as possible
                    ref = vox / shape
                    group_frac = group_frac - np.round(group_frac - ref)
                    # convert back to voxel coords
                    group = (group_frac * shape).astype(np.int32)
                    nx, ny, nz = shape
                    # also get the average frac coord when this group is combined
                    frac = merge_frac_coords_weighted(
                        frac_coords=group_frac,
                        values=data[
                            group[:, 0] % nx,
                            group[:, 1] % ny,
                            group[:, 2] % nz,
                        ],
                        ref_coord=ref,
                        wrap=False,
                    )
                cart = frac @ self.reference_grid.matrix

                graph.add_node(
                    f"{crit_name}_{crit_idx}",
                    type_idx=crit_type,
                    vox_coords=vox,
                    frac_coords=frac,
                    cart_coords=cart,
                    value=val,
                    voxel_group=group,
                    group_type=group_type,
                )

        # Helper to trace curved 1D integral paths from saddles
        minima_frac_arr = (
            np.ascontiguousarray(self.minima_frac, dtype=np.float64)
            if len(self.minima_frac) > 0
            else np.empty((0, 3), dtype=np.float64)
        )
        maxima_frac_arr = (
            np.ascontiguousarray(self.maxima_frac, dtype=np.float64)
            if len(self.maxima_frac) > 0
            else np.empty((0, 3), dtype=np.float64)
        )

        # Add saddle1 to minima connections (trace 1D stable manifold along -grad)
        traced_s1_pairs: set[tuple[int, int]] = set()
        if len(self.saddle1_frac) > 0 and len(minima_frac_arr) > 0:
            for s_idx, s_frac in enumerate(self.saddle1_frac):
                s_node = f"saddle1_{s_idx}"
                if s_node not in graph:
                    continue
                s_vox = np.ascontiguousarray(s_frac * shape, dtype=np.float64)
                vx, vy, vz = get_saddle_eigenvector(s_vox, data, False, 0.25)
                for sign in (1.0, -1.0):
                    raw_path, n_pts, target_idx, shx, shy, shz = trace_gradient_path(
                        s_vox,
                        sign * vx,
                        sign * vy,
                        sign * vz,
                        data,
                        minima_frac_arr,
                        shape,
                        False,
                        0.25,
                        0.15,
                        400,
                    )
                    if target_idx >= 0 and n_pts >= 2:
                        m_node = f"minima_{target_idx}"
                        if m_node in graph:
                            pf = raw_path[:n_pts].copy()
                            graph.add_edge(s_node, m_node, p0=pf[0], p1=pf[-1], path=pf)
                            graph.add_edge(
                                m_node, s_node, p0=pf[-1], p1=pf[0], path=pf[::-1]
                            )
                            traced_s1_pairs.add((s_idx, int(target_idx)))

        # Fallback straight connections for any saddle1-minima pairs not reached by RK2
        for saddle_idx, min_idx, image in self.saddle1_minima_connections:
            if (int(saddle_idx), int(min_idx)) in traced_s1_pairs:
                continue
            saddle_node = f"saddle1_{saddle_idx}"
            min_node = f"minima_{min_idx}"
            if saddle_node not in graph or min_node not in graph:
                continue

            saddle_frac = self._align_frac_to_ref(
                graph.nodes[saddle_node]["frac_coords"],
                graph.nodes[saddle_node]["vox_coords"] / shape,
            )
            min_group_frac = graph.nodes[min_node]["voxel_group"] / shape
            min_group_frac += INT_TO_IMAGE[image]

            d2 = np.sum((min_group_frac - saddle_frac) ** 2, axis=1)
            closest_coord = min_group_frac[int(np.argmin(d2))]
            pf = np.vstack((saddle_frac, closest_coord))

            graph.add_edge(
                saddle_node, min_node, p0=saddle_frac, p1=closest_coord, path=pf
            )
            graph.add_edge(
                min_node, saddle_node, p1=saddle_frac, p0=closest_coord, path=pf[::-1]
            )

        # Add saddle2 to maxima connections (trace 1D unstable manifold / bond paths along +grad)
        traced_s2_pairs: set[tuple[int, int]] = set()
        if len(self.saddle2_frac) > 0 and len(maxima_frac_arr) > 0:
            for s_idx, s_frac in enumerate(self.saddle2_frac):
                s_node = f"saddle2_{s_idx}"
                if s_node not in graph:
                    continue
                s_vox = np.ascontiguousarray(s_frac * shape, dtype=np.float64)
                vx, vy, vz = get_saddle_eigenvector(s_vox, data, True, 0.25)
                for sign in (1.0, -1.0):
                    raw_path, n_pts, target_idx, shx, shy, shz = trace_gradient_path(
                        s_vox,
                        sign * vx,
                        sign * vy,
                        sign * vz,
                        data,
                        maxima_frac_arr,
                        shape,
                        True,
                        0.25,
                        0.15,
                        400,
                    )
                    if target_idx >= 0 and n_pts >= 2:
                        m_node = f"maxima_{target_idx}"
                        if m_node in graph:
                            pf = raw_path[:n_pts].copy()
                            graph.add_edge(s_node, m_node, p0=pf[0], p1=pf[-1], path=pf)
                            graph.add_edge(
                                m_node, s_node, p0=pf[-1], p1=pf[0], path=pf[::-1]
                            )
                            traced_s2_pairs.add((s_idx, int(target_idx)))

        # Fallback straight connections for any saddle2-maxima pairs not reached by RK2
        for saddle_idx, max_idx, image in self.saddle2_maxima_connections:
            if (int(saddle_idx), int(max_idx)) in traced_s2_pairs:
                continue
            saddle_node = f"saddle2_{saddle_idx}"
            max_node = f"maxima_{max_idx}"
            if saddle_node not in graph or max_node not in graph:
                continue

            saddle_frac = self._align_frac_to_ref(
                graph.nodes[saddle_node]["frac_coords"],
                graph.nodes[saddle_node]["vox_coords"] / shape,
            )
            max_group_frac = graph.nodes[max_node]["voxel_group"] / shape
            max_group_frac += INT_TO_IMAGE[image]

            d2 = np.sum((max_group_frac - saddle_frac) ** 2, axis=1)
            closest_coord = max_group_frac[int(np.argmin(d2))]
            pf = np.vstack((saddle_frac, closest_coord))

            graph.add_edge(
                saddle_node, max_node, p0=saddle_frac, p1=closest_coord, path=pf
            )
            graph.add_edge(
                max_node, saddle_node, p1=saddle_frac, p0=closest_coord, path=pf[::-1]
            )

        # add saddle1 to saddle2 (with periodic-image-aware smoothed manifold BFS paths)
        saddle_saddle_connections = self.saddle_saddle_connections
        if len(saddle_saddle_connections) > 0:
            neighbor_transforms, _ = self.reference_grid.point_neighbor_transforms
            m_labels = self.manifold_labels
            for saddle1_idx, saddle2_idx, image in saddle_saddle_connections:
                saddle1_node = f"saddle1_{saddle1_idx}"
                saddle2_node = f"saddle2_{saddle2_idx}"
                if saddle1_node not in graph or saddle2_node not in graph:
                    continue

                s1_vox = self.saddle1_vox[int(saddle1_idx)]
                s2_vox = self.saddle2_vox[int(saddle2_idx)]
                img_int = int(image)
                shift_vec = INT_TO_IMAGE[img_int]
                saddle1_frac = self._align_frac_to_ref(
                    graph.nodes[saddle1_node]["frac_coords"],
                    s1_vox / shape,
                )
                saddle2_frac = (
                    self._align_frac_to_ref(
                        graph.nodes[saddle2_node]["frac_coords"],
                        s2_vox / shape,
                    )
                    + shift_vec
                )

                bfs_path = trace_saddle_saddle_path(
                    s1_vox, s2_vox, img_int, m_labels, neighbor_transforms, 80000
                )
                if len(bfs_path) >= 2:
                    # Anchor endpoints smoothly without 1.0-cell periodic jumps
                    bfs_path[0] = self._align_frac_to_ref(saddle1_frac, bfs_path[0])
                    bfs_path[-1] = self._align_frac_to_ref(saddle2_frac, bfs_path[-1])
                    pf = self._smooth_frac_path(bfs_path, iterations=5)
                else:
                    pf = np.vstack((saddle1_frac, saddle2_frac))

                graph.add_edge(
                    saddle1_node,
                    saddle2_node,
                    p0=pf[0],
                    p1=pf[-1],
                    path=pf,
                )
                graph.add_edge(
                    saddle2_node,
                    saddle1_node,
                    p1=pf[0],
                    p0=pf[-1],
                    path=pf[::-1],
                )

        return graph

    def to_dict(self, serializable: bool = False):
        def _fmt(arr):
            a = np.asarray(arr, dtype=np.float64)
            return a.tolist() if serializable else a

        return {
            "n_minima": int(len(self.minima_frac)),
            "n_saddle1": int(len(self.saddle1_frac)),
            "n_saddle2": int(len(self.saddle2_frac)),
            "n_maxima": int(len(self.maxima_frac)),
            "minima_frac": _fmt(self.minima_frac),
            "saddle1_frac": _fmt(self.saddle1_frac),
            "saddle2_frac": _fmt(self.saddle2_frac),
            "maxima_frac": _fmt(self.maxima_frac),
        }

    def to_plotter(self, **kwargs):
        """Return a CriticalPointsPlotter for visualizing critical points and paths."""
        from baderkit.plotting import CriticalPointsPlotter

        return CriticalPointsPlotter(self, **kwargs)
