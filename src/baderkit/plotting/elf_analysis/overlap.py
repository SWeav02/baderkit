# -*- coding: utf-8 -*-
"""Plotter for BasinOverlap (QTAIM vs. ELF overlap basins and polarization coloring)."""

from __future__ import annotations

import numpy as np

from baderkit.elf_analysis import BasinOverlap

from ..base.base_analysis import BaseAnalysis


class BasinOverlapPlotter(BaseAnalysis):
    """
    Visualize overlapping QTAIM atomic basins and ELF localization basins,
    with helpers for coloring features by polarization index or atomicity.
    """

    _label_grids = [
        "overlap_labels",
    ]
    _alt_label_names = {
        "overlap_labels": "overlap_basins",
    }

    def __init__(
        self,
        basin_overlap: BasinOverlap,
        grid_name: str = "reference_grid",
        **kwargs,
    ):
        self.basin_overlap = basin_overlap
        super().__init__(base_analysis=basin_overlap, grid_name=grid_name, **kwargs)

    @property
    def polarization_summary(self) -> list[dict]:
        """Return compact per-local-basin polarization and atomicity table rows."""
        pol = getattr(self.basin_overlap, "polarization_indexes", None)
        atom = getattr(self.basin_overlap, "atomicities", None)
        charges = getattr(self.basin_overlap.local_bader, "basin_charges", None)
        n = len(pol) if pol is not None else 0
        rows = []
        for i in range(n):
            rows.append(
                {
                    "basin_index": i,
                    "polarization_index": float(pol[i]) if pol is not None else None,
                    "atomicity": int(atom[i]) if atom is not None else None,
                    "charge": float(charges[i]) if charges is not None else None,
                }
            )
        return rows
