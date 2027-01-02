# -*- coding: utf-8 -*-
"""Plotter for ElfRadii (Voronoi partitioning planes and 1D ELF bond profiles)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from baderkit.elf_analysis import ElfRadii
from baderkit.plotting.scene import SceneState, build_voronoi_planes

from ..toolkit.grid import GridPlotter


class ElfRadiiPlotter(GridPlotter):
    """
    Visualize ElfRadii partitioning planes and extract 1D ELF profiles along
    interatomic bonds.
    """

    def __init__(
        self,
        elf_radii: ElfRadii,
        grid_name: str = "reference_grid",
        show_planes: bool = True,
        plane_opacity: float = 0.35,
        plane_color: str = "#4C8BF5",
        **kwargs,
    ):
        self.elf_radii = elf_radii
        self._grid_name = grid_name
        self._show_planes = show_planes
        self._plane_opacity = float(plane_opacity)
        self._plane_color = plane_color
        grid = getattr(elf_radii, grid_name)
        super().__init__(grid=grid, **kwargs)
        self.show_surface = False
        self.show_caps = False

    def get_voronoi_planes(self) -> list[dict]:
        """Return Voronoi plane polygons suitable for 3D rendering or export."""
        return build_voronoi_planes(self.elf_radii)

    def get_elf_profile(
        self, site_idx: int, neighbor_idx: int, n_points: int = 100
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Sample the reference ELF field along the line connecting two atoms."""
        grid = getattr(self.elf_radii, self._grid_name)
        struct = self.elf_radii.structure
        f0 = np.asarray(struct[site_idx].frac_coords, dtype=np.float64)
        f1 = np.asarray(struct[neighbor_idx].frac_coords, dtype=np.float64)
        # Shortest periodic displacement
        df = f1 - f0 - np.round(f1 - f0)
        ts = np.linspace(0.0, 1.0, max(2, int(n_points)))
        fracs = (f0[None, :] + ts[:, None] * df[None, :]) % 1.0
        dist_total = float(
            np.linalg.norm(df @ np.asarray(grid.matrix, dtype=np.float64))
        )
        values = grid.values_at(fracs, method="linear")
        return ts * dist_total, values

    def to_scene_state(self) -> SceneState:
        state = super().to_scene_state()
        state.show_voronoi = self._show_planes
        return state
