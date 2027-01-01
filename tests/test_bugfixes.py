# -*- coding: utf-8 -*-
"""Regression tests for pre-existing bugfixes."""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from baderkit.bader import Bader
from baderkit.critical_points.critical_points import CriticalPoints
from baderkit.elf_analysis import BasinOverlap
from baderkit.elf_analysis.badelf.badelf_numba import get_outside_partition_assignments
from baderkit.global_numba.basic import coords_to_flat, get_transforms_in_radius
from baderkit.global_numba.persistence import group_by_low_approx_persistence
from baderkit.toolkit import Grid

TEST_FOLDER = Path(__file__).parent / "test_files"
TEST_CHGCAR = TEST_FOLDER / "CHGCAR"
TEST_ELFCAR = TEST_FOLDER / "ELFCAR"


def test_outside_partition_keeps_largest_fractions():
    """When >10 neighbor sites exist, keep the 10 largest weights, not smallest."""
    nx = ny = nz = 7
    max_val = 12
    data = np.ones((nx, ny, nz), dtype=np.float64)
    labels = np.full((nx, ny, nz), max_val, dtype=np.int64)
    exclude_mask = np.zeros((nx, ny, nz), dtype=np.bool_)

    # Place 12 distinct neighbor labels around center (3, 3, 3).
    # Labels 0..5 sit at distance 1 (weight 1.0 each), labels 6..11 sit at distance sqrt(2)
    # (weight 1/sqrt(2) each). Label 0 gets an extra neighbor at distance sqrt(2) to be unique max.
    near_offsets = [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ]
    diag_offsets = [
        (1, 1, 0),
        (1, -1, 0),
        (-1, 1, 0),
        (-1, -1, 0),
        (1, 0, 1),
        (1, 0, -1),
    ]
    extra_diag_offsets = [(-1, 0, 1), (-1, 0, -1)]
    for lbl, (di, dj, dk) in enumerate(near_offsets):
        labels[3 + di, 3 + dj, 3 + dk] = lbl
    for lbl, (di, dj, dk) in enumerate(diag_offsets, start=6):
        labels[3 + di, 3 + dj, 3 + dk] = lbl
    # Give label 11 (smallest weight at sqrt(2)) zero extra hits, while label 0 gets 2 extra hits
    for di, dj, dk in extra_diag_offsets:
        labels[3 + di, 3 + dj, 3 + dk] = 0

    transforms = np.array(
        near_offsets + diag_offsets + extra_diag_offsets, dtype=np.int64
    )
    dists = np.array(
        [1.0] * len(near_offsets)
        + [np.sqrt(2.0)] * (len(diag_offsets) + len(extra_diag_offsets)),
        dtype=np.float64,
    )
    breaks = np.array([len(transforms) - 1], dtype=np.int64)
    charges = np.zeros(max_val, dtype=np.float64)
    volumes = np.zeros(max_val, dtype=np.float64)

    # Mark all non-center voxels as excluded so only (3, 3, 3) is assigned
    exclude_mask[:] = True
    exclude_mask[3, 3, 3] = False

    out_labels, out_charges, _ = get_outside_partition_assignments(
        data,
        labels,
        exclude_mask,
        transforms,
        dists,
        breaks,
        charges,
        volumes,
        max_val,
    )
    # Highest-weight site is label 0
    assert out_labels[3, 3, 3] == 0
    # Label 0 (largest) must receive charge; all 6 near sites (0..5) must be kept
    assert out_charges[0] > 0.0
    assert np.all(out_charges[:6] > 0.0)
    # Exactly 10 sites kept out of 12 (the 2 dropped must be from labels 6..11, never 0..5)
    assert np.count_nonzero(out_charges > 0.0) == 10


def test_persistence_does_not_merge_separated_maxima():
    """Two distinct maxima separated by a deep valley must not be merged."""
    nx = ny = nz = 12
    data = np.full((nx, ny, nz), 0.1, dtype=np.float64)
    # Two sharp maxima separated by 4 voxels with a deep 0.1 valley between them
    data[2, 6, 6] = 10.0
    data[6, 6, 6] = 9.0
    ny_nz = ny * nz
    labels = np.arange(nx * ny * nz, dtype=np.int64)
    images = np.zeros((nx * ny * nz, 3), dtype=np.int8)

    ext_vox = np.array([[2, 6, 6], [6, 6, 6]], dtype=np.int64)
    ext_labels = np.array(
        [
            coords_to_flat(2, 6, 6, ny_nz, nz),
            coords_to_flat(6, 6, 6, ny_nz, nz),
        ],
        dtype=np.int64,
    )
    ext_values = np.array([10.0, 9.0], dtype=np.float64)
    matrix = np.eye(3, dtype=np.float64) * 12.0
    transforms, transform_dists = get_transforms_in_radius(6.0, nx, ny, nz, matrix)

    out_labels, _ = group_by_low_approx_persistence(
        data=data,
        labels=labels,
        images=images,
        extrema_values=ext_values,
        extrema_labels=ext_labels,
        extrema_vox=ext_vox,
        transforms=transforms,
        transform_dists=transform_dists,
        use_minima=False,
        persistence_tol=0.1,
        matrix=matrix,
        interp_method="linear",
    )
    assert out_labels[ext_labels[0]] == ext_labels[0]
    assert out_labels[ext_labels[1]] == ext_labels[1]


def test_neargrid_preserves_vacuum():
    """Neargrid refinement must keep vacuum voxels labeled as vacuum."""
    shape = (12, 12, 12)
    coords = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    center = np.array([6, 6, 6])[:, None, None, None]
    r2 = np.sum((coords - center) ** 2, axis=0)
    # vacuum_tol is compared against charge density (total / cell_volume = total / 1000)
    data = np.exp(-r2 / 3.0) * 1000.0
    data[r2 > 16] = 0.0

    struct = Structure(Lattice.cubic(10.0), ["H"], [[0.5, 0.5, 0.5]])
    grid = Grid(structure=struct, data={"total": data})
    bader = Bader(charge_grid=grid, method="neargrid", vacuum_tol=0.05)

    vacuum_label = len(bader.maxima_vox)
    assert vacuum_label == 1
    assert bader.vacuum_mask.any()
    assert np.all(bader.maxima_basin_labels[bader.vacuum_mask] == vacuum_label)
    assert bader.maxima_basin_labels[6, 6, 6] == 0


def test_saddle_connections_aligned():
    """saddle2_vox and saddle2_connections stay aligned and preserve ELF basin symmetry."""
    elf = Grid.from_vasp(TEST_ELFCAR)
    bader = Bader(charge_grid=elf)
    assert len(bader.saddle2_vox) == len(bader.saddle2_connections)

    overlap = BasinOverlap.from_vasp(TEST_CHGCAR, TEST_ELFCAR)
    depths = overlap.attractor_depths
    assert depths[9] == pytest.approx(depths[10], rel=1e-12)
    assert depths[10] == pytest.approx(depths[11], rel=1e-12)
    assert depths[12] == pytest.approx(depths[13], rel=1e-12)
    assert depths[13] == pytest.approx(depths[14], rel=1e-12)


def test_critical_points_extrema_persistence_groups():
    """CriticalPoints group type properties must not call removed get_betti_numbers."""
    chg = Grid.from_vasp(TEST_CHGCAR)
    cp = CriticalPoints(charge_grid=chg)
    assert len(cp.maxima_group_types) == len(cp.bader.maxima_vox)
    assert len(cp.minima_group_types) == len(cp.bader.minima_vox)
