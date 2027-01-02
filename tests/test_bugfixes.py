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


def test_critical_points_ca2n_no_segfault_and_deterministic():
    """CriticalPoints on Ca2N CHGCAR/ELFCAR must be deterministic without segfaults."""
    chg = Grid.from_vasp(TEST_CHGCAR)
    elf = Grid.from_vasp(TEST_ELFCAR)
    for method in ("neargrid-weight", "neargrid", "weight"):
        counts = []
        for _ in range(3):
            cp = CriticalPoints(charge_grid=chg, reference_grid=elf, method=method)
            counts.append(
                (
                    len(cp.maxima_frac),
                    len(cp.minima_frac),
                    len(cp.saddle1_frac),
                    len(cp.saddle2_frac),
                )
            )
        assert len(set(counts)) == 1, f"Non-deterministic {method}: {counts}"


def test_saddles_subvoxel_refined_and_curved_morse_paths():
    """Saddles refine to small gradients and morse_graph edges carry curved paths."""
    from baderkit.global_numba.interpolation import spline_grad_and_hess

    chg = Grid.from_vasp(TEST_CHGCAR)
    cp = CriticalPoints(charge_grid=chg, reference_grid=chg, method="weight")
    shape = np.asarray(chg.shape, dtype=np.float64)
    for sfrac in cp.saddle2_frac:
        g, _ = spline_grad_and_hess(sfrac * shape, chg.total, 0.25)
        assert float(np.linalg.norm(g)) < 5e-3
    mg = cp.morse_graph
    assert len(mg.edges) > 0
    assert any(len(d.get("path", [])) > 2 for d in mg.edges.values())
    # Monotonic saddle-saddle pairs and zero periodic 1-cell wrap streaks on traced paths
    for s1, s2, _ in cp.saddle_saddle_connections:
        assert cp.saddle2_values[s2] >= cp.saddle1_values[s1] - 1e-4
    for (u, v, _), d in mg.edges.items():
        p = d.get("path")
        if p is None or len(p) < 2:
            continue
        types = {mg.nodes[u].get("type_idx"), mg.nodes[v].get("type_idx")}
        if types == {1, 2} or len(p) > 2:
            max_jump = float(np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            assert max_jump < 0.25, f"Periodic wrap jump on {u}->{v}: {max_jump}"
    d = cp.to_dict(serializable=True)
    assert d["n_saddle2"] == len(cp.saddle2_frac)


def test_structure_cartesian_init_and_ca2n_niggli_primitive_transforms():
    """Structure(coords_are_cartesian=True) must not modulo Angstrom coords."""
    from pymatgen.core import Lattice

    from baderkit.toolkit.structure import Structure
    from baderkit.toolkit.transform import transform_structure_and_grids

    lat = Lattice.cubic(5.0)
    cart_pts = [[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]]
    st = Structure(lat, ["Si", "Si"], cart_pts, coords_are_cartesian=True)
    np.testing.assert_allclose(st.cart_coords, cart_pts, atol=1e-6)
    np.testing.assert_allclose(
        st.frac_coords, [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], atol=1e-6
    )

    chg = Grid.from_vasp(TEST_CHGCAR)
    s_conv, gs_conv, _ = transform_structure_and_grids(
        chg.structure, {"charge_grid": chg}, mode="conventional"
    )
    assert len(s_conv) == 9
    conv_min_d = float(np.min(s_conv.distance_matrix + np.eye(len(s_conv)) * 99.0))

    # conventional -> niggli preserves geometry, distances, electron count & density
    s_nig, gs_nig, info_nig = transform_structure_and_grids(
        s_conv, gs_conv, mode="niggli"
    )
    assert len(s_nig) == 9
    assert info_nig["det"] == pytest.approx(1.0, abs=1e-4)
    assert gs_nig["charge_grid"].total.mean() == pytest.approx(
        gs_conv["charge_grid"].total.mean(), rel=1e-3
    )
    nig_min_d = float(np.min(s_nig.distance_matrix + np.eye(len(s_nig)) * 99.0))
    assert nig_min_d == pytest.approx(conv_min_d, abs=1e-3)
    for idx in range(len(s_nig)):
        v_orig = gs_conv["charge_grid"].values_at(
            s_conv.lattice.get_fractional_coords(s_nig[idx].coords) % 1.0
        )
        v_new = gs_nig["charge_grid"].values_at(s_nig[idx].frac_coords % 1.0)
        assert v_new == pytest.approx(v_orig, rel=1e-2, abs=1e-2)

    # conventional -> primitive preserves geometry, distances & electron count
    s_prim, gs_prim, info_prim = transform_structure_and_grids(
        s_conv, gs_conv, mode="primitive"
    )
    assert len(s_prim) == 3
    assert info_prim["vol_ratio"] == pytest.approx(1.0 / 3.0, rel=1e-3)
    assert gs_prim["charge_grid"].total.mean() == pytest.approx(25.0, rel=1e-2)
    prim_min_d = float(np.min(s_prim.distance_matrix + np.eye(len(s_prim)) * 99.0))
    assert prim_min_d == pytest.approx(conv_min_d, abs=1e-3)
