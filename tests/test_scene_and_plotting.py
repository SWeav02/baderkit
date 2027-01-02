# -*- coding: utf-8 -*-
"""Tests for the backend-agnostic scene engine and expanded plotting API."""

import struct
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from baderkit.critical_points.critical_points import CriticalPoints
from baderkit.elf_analysis import BasinOverlap, ElfRadii
from baderkit.plotting.scene import (
    MeshBuffer,
    SceneState,
    build_atoms_and_bonds,
    build_isosurface,
    build_slice_plane,
    export_glb,
    export_obj,
    export_stl,
    export_webgl_html,
    extract_isosurface,
)
from baderkit.toolkit import Grid

TEST_FOLDER = Path(__file__).parent / "test_files"
TEST_CHGCAR = TEST_FOLDER / "CHGCAR"
TEST_ELFCAR = TEST_FOLDER / "ELFCAR"


def _make_sphere_grid(shape=(16, 16, 16)):
    coords = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    center = np.array([s / 2.0 for s in shape])[:, None, None, None]
    r2 = np.sum((coords - center) ** 2, axis=0)
    data = np.exp(-r2 / 8.0)
    struct = Structure(Lattice.cubic(10.0), ["Si"], [[0.5, 0.5, 0.5]])
    return Grid(structure=struct, data={"total": data})


def test_scene_state_roundtrip_and_patch():
    state = SceneState()
    state.update(
        {
            "camera": {"hkl": [0, 0, 1], "distance": 22.0},
            "bonds": {"show": False},
            "basin_mode": "atom",
            "visible_atoms_basins": [0, 2],
        }
    )
    rebuilt = SceneState.from_dict(state.to_dict())
    assert rebuilt.camera.hkl == (0, 0, 1)
    assert rebuilt.camera.distance == 22.0
    assert rebuilt.bonds.show is False
    assert rebuilt.basin_mode == "atom"
    assert rebuilt.visible_atoms_basins == [0, 2]


def test_marching_tetrahedra_and_mesh_buffer_binary():
    grid = _make_sphere_grid()
    verts, normals, indices = extract_isosurface(
        grid.total,
        iso_value=0.5,
        lattice=grid.matrix,
        periodic_pad=True,
        smooth=True,
        smooth_iterations=6,
    )
    assert len(verts) > 20
    assert verts.shape == normals.shape
    assert len(indices) % 3 == 0
    # Normals should be unit length
    norms = np.linalg.norm(normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Every triangle face normal must point consistently outward from sphere center
    center = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    tris = verts[indices.reshape(-1, 3)]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    centroids = tris.mean(axis=1) - center
    dots = np.sum(fn * centroids, axis=1)
    assert np.all(dots > 0), f"Found {(dots <= 0).sum()} inverted face normals"

    scalars = np.linspace(0.0, 1.0, len(verts), dtype=np.float32)
    mb = MeshBuffer(vertices=verts, normals=normals, indices=indices, scalars=scalars)
    raw = mb.to_binary()
    assert raw[:4] == b"BKMB"
    decoded = MeshBuffer.from_binary(raw)
    assert np.allclose(decoded.vertices, mb.vertices)
    assert np.allclose(decoded.normals, mb.normals)
    assert np.array_equal(decoded.indices, mb.indices)
    assert np.allclose(decoded.scalars, mb.scalars)


def test_mesh_and_html_exporters(tmp_path):
    grid = _make_sphere_grid()
    mesh = build_isosurface(grid, iso_value=0.5, smooth_iterations=4)
    assert mesh.n_triangles > 0

    stl_path = export_stl(mesh, tmp_path / "surf.stl")
    stl_bytes = stl_path.read_bytes()
    tri_count = struct.unpack_from("<I", stl_bytes, 80)[0]
    assert tri_count == mesh.n_triangles
    assert len(stl_bytes) == 84 + 50 * tri_count

    obj_path = export_obj(mesh, tmp_path / "surf.obj")
    obj_text = obj_path.read_text(encoding="utf-8")
    assert "v " in obj_text and "vn " in obj_text and "f " in obj_text

    glb_path = export_glb(mesh, tmp_path / "surf.glb")
    glb_bytes = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    assert magic == 0x46546C67 and version == 2 and total_len == len(glb_bytes)

    atoms = build_atoms_and_bonds(grid.structure)
    html_path = export_webgl_html(atoms, tmp_path / "view.html", surface_mesh=mesh)
    assert "BKMB" not in html_path.read_text(encoding="utf-8")
    assert "Three" in html_path.read_text(
        encoding="utf-8"
    ) or "three" in html_path.read_text(encoding="utf-8")


def test_build_isosurface_roi_mask_and_slice():
    grid = _make_sphere_grid()
    mask = grid.total > 0.3
    mesh_masked = build_isosurface(grid, iso_value=0.4, mask=mask, smooth_iterations=2)
    assert mesh_masked.n_triangles > 0

    sl = build_slice_plane(
        grid, hkl=(0, 0, 1), offset=0.5, resolution=32, contour_levels=5
    )
    assert sl["resolution"] == 32
    assert len(sl["values"]) == 32 and len(sl["values"][0]) == 32
    assert sl["max"] > sl["min"]
    assert len(sl["corners"]) == 4


def test_new_plotters_and_base_analysis_grid_name_fix():
    pytest.importorskip("pyvista")
    chg = Grid.from_vasp(TEST_CHGCAR)
    elf = Grid.from_vasp(TEST_ELFCAR)

    # ElfRadiiPlotter
    radii = ElfRadii(charge_grid=chg, reference_grid=elf)
    rp = radii.to_plotter(off_screen=True)
    dists, vals = rp.get_elf_profile(0, 1, n_points=25)
    assert len(dists) == 25 and len(vals) == 25
    assert rp.to_scene_state().show_voronoi is True
    rp.plotter.close()

    # BasinOverlapPlotter (exercises fixed BaseAnalysis.grid_name.setter!)
    overlap = BasinOverlap(charge_grid=chg, reference_grid=elf)
    op = overlap.to_plotter(off_screen=True)
    assert len(op.polarization_summary) > 0
    op.grid_name = "charge_grid"
    assert op.grid_name == "charge_grid"
    op.plotter.close()

    # CriticalPoints.to_plotter()
    cp = CriticalPoints(charge_grid=chg)
    cpp = cp.to_plotter(off_screen=True)
    assert cpp is not None
    cpp.plotter.close()


def test_isosurface_boundary_caps_clean():
    # Create a corner-centered sphere that intersects all 6 periodic unit-cell faces
    shape = (12, 12, 12)
    ix, iy, iz = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    dx = np.minimum(ix, shape[0] - ix)
    dy = np.minimum(iy, shape[1] - iy)
    dz = np.minimum(iz, shape[2] - iz)
    data = np.exp(-(dx * dx + dy * dy + dz * dz) / 10.0)
    lat = np.array([[10.0, 0.0, 0.0], [2.0, 9.0, 0.0], [0.0, 1.0, 11.0]])

    verts, normals, indices = extract_isosurface(
        data,
        iso_value=0.45,
        lattice=lat,
        periodic_pad=True,
        smooth=True,
        smooth_iterations=10,
        cap_boundary=True,
    )
    assert len(verts) > 0 and len(indices) > 0
    assert np.all(np.isfinite(verts))
    assert np.all(np.isfinite(normals))
    norms = np.linalg.norm(normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # All vertices must stay within [0, 1]^3 fractional cell bounds (no padded spill)
    frac = verts.astype(np.float64) @ np.linalg.inv(lat)
    assert np.all(frac >= -1e-3) and np.all(frac <= 1.0 + 1e-3)

    # No degenerate zero-area triangles on capped faces
    tris = verts[indices.reshape(-1, 3)]
    areas = 0.5 * np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
    )
    assert np.all(areas > 1e-8)

    # Cap scalars: NaN on curved surface, finite >= iso on flat boundary caps
    v2, n2, i2, sc2 = extract_isosurface(
        data,
        iso_value=0.45,
        lattice=lat,
        periodic_pad=True,
        smooth=True,
        smooth_iterations=6,
        cap_boundary=True,
        return_cap_scalars=True,
    )
    assert len(sc2) == len(v2)
    assert np.any(np.isnan(sc2)) and np.any(np.isfinite(sc2))
    assert np.all(sc2[np.isfinite(sc2)] >= 0.45 - 1e-6)


def test_polyhedra_atom_overrides_and_cp_connectors():
    from baderkit.plotting.scene import (
        AtomStyle,
        PolyhedraStyle,
        build_critical_points,
    )

    chg = Grid.from_vasp(TEST_CHGCAR)

    # Periodic polyhedra on Ca2N should produce NCa6 octahedra across cell boundaries
    geom = build_atoms_and_bonds(
        chg.structure,
        atom_style=AtomStyle(show=False, color_overrides={"Ca": "#ff0000"}),
        polyhedra_style=PolyhedraStyle(show=True, cutoff_scale=1.25),
    )
    assert geom["atoms"] == []
    assert len(geom["species_defaults"]) >= 2
    ca_meta = next(d for d in geom["species_defaults"] if d["species"] == "Ca")
    assert ca_meta["color"] == "#ff0000"
    assert len(geom["polyhedra"]) > 0

    # Critical points must include Morse-graph periodic connectors
    cp = CriticalPoints(charge_grid=chg)
    cp_data = build_critical_points(cp)
    assert len(cp_data["points"]) > 0
    assert "connections" in cp_data
    total_conns = sum(len(v) for v in cp_data["connections"].values())
    assert total_conns > 0


def test_topological_slice_log_contours_and_boundaries():
    from baderkit.bader import Bader

    chg = Grid.from_vasp(TEST_CHGCAR)
    bader = Bader(charge_grid=chg, method="ongrid", valence_counts={"Ca": 10, "N": 5})
    sl = build_slice_plane(
        chg,
        hkl=(0, 0, 1),
        offset=0.5,
        resolution=40,
        contour_levels=10,
        log_contours=True,
        analysis=bader,
        include_topology=True,
    )
    assert sl["log_contours"] is True
    assert len(sl["contours"]) > 0
    topo = sl["topology"]
    assert len(topo["basin_boundaries"]) > 0
    assert len(topo["basin_polylines"]) > 0
    assert isinstance(topo["atoms"], list)
    assert isinstance(topo["critical_points"], list)

    # Morse-graph availability flag: False on Bader, True on CriticalPoints
    from baderkit.plotting.scene import build_critical_points

    assert build_critical_points(bader)["has_morse_graph"] is False
    cp = CriticalPoints(charge_grid=chg)
    assert build_critical_points(cp)["has_morse_graph"] is True


def test_slice_plane_unit_cell_clipping():
    chg = Grid.from_vasp(TEST_CHGCAR)

    sl_clip = build_slice_plane(chg, hkl=(1, 1, 1), offset=0.5, clip_to_cell=True)
    sl_full = build_slice_plane(chg, hkl=(1, 1, 1), offset=0.5, clip_to_cell=False)

    assert sl_clip["clip_to_cell"] is True
    assert sl_full["clip_to_cell"] is False
    assert len(sl_clip["clip_polygon"]) >= 3
    assert len(sl_clip["clip_polygon_3d"]) == len(sl_clip["clip_polygon"])

    # Normalized polygon vertices stay inside [0, 1]^2
    for u, v in sl_clip["clip_polygon"]:
        assert -1e-6 <= u <= 1.0 + 1e-6
        assert -1e-6 <= v <= 1.0 + 1e-6

    # 3D clip polygon stays inside the [0, 1]^3 unit cell
    inv_lat = np.linalg.inv(np.asarray(chg.matrix, dtype=np.float64))
    frac = np.asarray(sl_clip["clip_polygon_3d"], dtype=np.float64) @ inv_lat
    assert np.all(frac >= -1e-5) and np.all(frac <= 1.0 + 1e-5)

    # Clipped bounding area is strictly <= unclipped cell-corner bounding box
    area_clip = (sl_clip["u_range"][1] - sl_clip["u_range"][0]) * (
        sl_clip["v_range"][1] - sl_clip["v_range"][0]
    )
    area_full = (sl_full["u_range"][1] - sl_full["u_range"][0]) * (
        sl_full["v_range"][1] - sl_full["v_range"][0]
    )
    assert area_clip <= area_full + 1e-6


def test_voronoi_planes_facets_and_caps_only_and_manifolds():
    from baderkit.elf_analysis import Badelf
    from baderkit.plotting.scene import (
        build_isosurface,
        build_manifold_surface,
        build_voronoi_planes,
    )

    chg = Grid.from_vasp(TEST_CHGCAR)
    elf = Grid.from_vasp(TEST_ELFCAR)

    # 1. Voronoi planes extracted as CCW polygon facets from Badelf & ElfRadii
    badelf = Badelf(charge_grid=chg, reference_grid=elf)
    planes_b = build_voronoi_planes(badelf)
    planes_e = build_voronoi_planes(badelf.elf_radii)
    assert len(planes_b) > 0
    assert len(planes_e) == len(planes_b)
    for pl in planes_b:
        assert len(pl["corners"]) >= 3

    # 2. Independent isosurface vs boundary caps toggles
    iso = float(0.25 * (chg.total.min() + chg.total.max()))
    m_both = build_isosurface(chg, iso, cap_boundary=True, include_surface=True)
    m_surf = build_isosurface(chg, iso, cap_boundary=False, include_surface=True)
    m_caps = build_isosurface(chg, iso, cap_boundary=True, include_surface=False)
    m_none = build_isosurface(chg, iso, cap_boundary=False, include_surface=False)
    assert m_both.n_triangles > 0
    assert m_surf.n_triangles > 0
    assert m_caps.n_triangles > 0
    assert m_none.n_triangles == 0
    assert m_caps.n_triangles < m_both.n_triangles

    # 3. 2D Morse manifold surfaces (smooth MT)
    cp = CriticalPoints(charge_grid=chg, reference_grid=chg, method="weight")
    zf = build_manifold_surface(cp, manifold="zero_flux", smooth_iterations=4)
    mw = build_manifold_surface(cp, manifold="minima_walls", smooth_iterations=4)
    assert zf.n_triangles > 0
    assert mw.n_triangles > 0

    # 4. Fit plane to atoms & SceneState CP colors / line width persistence
    from baderkit.plotting.scene import fit_plane_to_points

    lat = np.diag([5.0, 5.0, 8.0])
    f001 = fit_plane_to_points(lat, np.array([[0, 0, 4], [2, 0, 4], [0, 3, 4]]))
    assert f001["hkl"] in ([0, 0, 1], [0, 0, -1])
    assert f001["offset"] == pytest.approx(0.5, abs=1e-4)
    f110 = fit_plane_to_points(lat, np.array([[0, 0, 0], [1, -1, 0], [0, 0, 4]]))
    assert f110["hkl"] in ([1, 1, 0], [-1, -1, 0])

    sc = SceneState()
    sc.update({"manifold_line_width": 0.06, "cp_colors": {"maxima": "#ff1122"}})
    sc2 = SceneState.from_dict(sc.to_dict())
    assert sc2.manifold_line_width == pytest.approx(0.06)
    assert sc2.cp_colors["maxima"] == "#ff1122"
    assert sc2.cp_colors["minima"] == "#0020BD"


def test_expanded_bounds_atoms_lattice_and_isosurface():
    from baderkit.plotting.scene import SupercellBounds, build_atoms_and_bonds

    chg = Grid.from_vasp(TEST_CHGCAR)
    b1 = SupercellBounds()
    b2 = SupercellBounds(a_max=2.0, b_max=2.0, c_max=1.0)

    g1 = build_atoms_and_bonds(chg.structure, bounds=b1)
    g2 = build_atoms_and_bonds(chg.structure, bounds=b2)
    assert len(g2["lattice_edges"]) > len(g1["lattice_edges"])
    expected_center = np.array([1.0, 1.0, 0.5]) @ chg.structure.lattice.matrix
    np.testing.assert_allclose(g2["center"], expected_center, atol=1e-6)
    assert len(g2["atoms"]) > len(g1["atoms"])

    iso = float(np.percentile(chg.total, 80))
    m1 = build_isosurface(chg, iso, cap_boundary=True, bounds=b1)
    m2 = build_isosurface(chg, iso, cap_boundary=True, bounds=b2)
    assert m1.n_triangles > 0
    assert m2.n_triangles > m1.n_triangles
    # Expanded mesh should extend past the original unit cell span
    ext1 = m1.vertices.max(axis=0) - m1.vertices.min(axis=0)
    ext2 = m2.vertices.max(axis=0) - m2.vertices.min(axis=0)
    assert np.linalg.norm(ext2) > np.linalg.norm(ext1) * 1.2


def test_periodic_manifolds_flush_and_repeat_toggles():
    from baderkit.critical_points import CriticalPoints
    from baderkit.plotting.scene import (
        SupercellBounds,
        build_atoms_and_bonds,
        build_critical_points,
        build_manifold_surface,
    )

    chg = Grid.from_vasp(TEST_CHGCAR)
    cp = CriticalPoints(charge_grid=chg, reference_grid=chg, method="weight")
    inv_lat = np.linalg.inv(chg.matrix)

    # 1. Periodic 2D Morse manifolds reach flush to [0, 1]^3 faces with zero NaNs
    for kind in ("zero_flux", "minima_walls"):
        m = build_manifold_surface(cp, manifold=kind)
        assert m.n_triangles > 0
        assert np.all(np.isfinite(m.vertices))
        assert np.all(np.isfinite(m.normals))
        fc = m.vertices.astype(np.float64) @ inv_lat
        assert np.all(fc.min(axis=0) <= 0.01)
        assert np.all(fc.max(axis=0) >= 0.99)

    # 2. Per-object repeat toggles work independently
    b_unit = SupercellBounds()
    b_no_rep = SupercellBounds(
        a_max=2.0,
        b_max=2.0,
        c_max=1.0,
        repeat_atoms=False,
        repeat_bonds=False,
        repeat_polyhedra=False,
        repeat_lattice=False,
        repeat_isosurface=False,
        repeat_overlays=False,
    )
    b_all_rep = SupercellBounds(a_max=2.0, b_max=2.0, c_max=1.0)
    g_unit = build_atoms_and_bonds(chg.structure, bounds=b_unit)
    g_no = build_atoms_and_bonds(chg.structure, bounds=b_no_rep)
    g_all = build_atoms_and_bonds(chg.structure, bounds=b_all_rep)
    assert len(g_no["atoms"]) == len(g_unit["atoms"])
    assert len(g_no["lattice_edges"]) == len(g_unit["lattice_edges"])
    assert len(g_all["atoms"]) > len(g_unit["atoms"])
    assert len(g_all["lattice_edges"]) > len(g_unit["lattice_edges"])

    iso = float(np.percentile(chg.total, 80))
    m_unit = build_isosurface(chg, iso, cap_boundary=True, bounds=b_unit)
    m_no = build_isosurface(chg, iso, cap_boundary=True, bounds=b_no_rep)
    assert m_no.n_triangles == m_unit.n_triangles

    cp_unit = build_critical_points(cp, bounds=b_unit)
    cp_no = build_critical_points(cp, bounds=b_no_rep)
    cp_all = build_critical_points(cp, bounds=b_all_rep)
    assert len(cp_no["points"]) == len(cp_unit["points"])
    assert len(cp_all["points"]) > len(cp_unit["points"])


def test_slice_plane_physical_aspect_ratio_ranges():
    from baderkit.plotting.scene import build_slice_plane

    chg = Grid.from_vasp(TEST_CHGCAR)
    sl = build_slice_plane(
        chg, hkl=(0, 1, -1), offset=0.5, resolution=80, clip_to_cell=True
    )
    du = abs(sl["u_range"][1] - sl["u_range"][0])
    dv = abs(sl["v_range"][1] - sl["v_range"][0])
    assert du > 0 and dv > 0
    # Ca2N (0 1 -1) slice is strongly elongated (not square)
    ratio = max(du, dv) / min(du, dv)
    assert ratio > 1.35


def test_masked_isosurface_caps_all_six_faces():
    from baderkit.elf_analysis.elf_labeler.elf_labeler import ElfLabeler

    chg = Grid.from_vasp(TEST_CHGCAR)
    elf = Grid.from_vasp(TEST_FOLDER / "ELFCAR")
    el = ElfLabeler(charge_grid=chg, reference_grid=elf)
    inv_lat = np.linalg.inv(elf.matrix)

    for t_idx in (0, 1, 2):
        mask = el.type_basin_labels == t_idx
        caps = build_isosurface(
            elf, 0.0869, mask=mask, cap_boundary=True, include_surface=False
        )
        assert caps.n_triangles > 0
        fc = caps.vertices.astype(np.float64) @ inv_lat
        neg = [int(np.sum(fc[:, d] < 1e-3)) for d in range(3)]
        pos = [int(np.sum(fc[:, d] > 1 - 1e-3)) for d in range(3)]
        assert neg == pos
        assert all(c > 0 for c in pos)
