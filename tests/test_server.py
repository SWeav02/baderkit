# -*- coding: utf-8 -*-
"""Integration tests for the stdlib HTTP/SSE/binary sidecar server & memory governor."""

import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from baderkit.plotting.scene import MeshBuffer
from baderkit.ui.server import create_server

TEST_FOLDER = Path(__file__).parent / "test_files"
TEST_CHGCAR = TEST_FOLDER / "CHGCAR"
TEST_ELFCAR = TEST_FOLDER / "ELFCAR"


@pytest.fixture()
def live_server():
    srv = create_server(
        host="127.0.0.1", port=0, token="test-secret-token", max_ram_mb=512.0
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    try:
        yield srv, base, "test-secret-token"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def _req(
    base: str, path: str, token: str | None = None, method: str = "GET", body=None
):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(f"{base}{path}", data=data, headers=headers, method=method)
    return urlopen(req, timeout=60)


def test_health_and_auth_enforcement(live_server):
    _, base, token = live_server
    with _req(base, "/api/health") as resp:
        data = json.loads(resp.read().decode("utf-8"))
        assert data["status"] == "ok"

    # Protected endpoint must reject missing/invalid token
    with pytest.raises(HTTPError) as exc:
        _req(base, "/api/tabs")
    assert exc.value.code == 401

    with _req(base, "/api/tabs", token=token) as resp:
        assert json.loads(resp.read().decode("utf-8"))["tabs"] == []


def test_multi_tab_dedup_analysis_mesh_slice_and_bkit(live_server, tmp_path):
    srv, base, token = live_server

    # Open two tabs pointing to the exact same CHGCAR -> deduplicated to 1 GridStore entry
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR), "reference_path": str(TEST_ELFCAR)},
    ) as r1:
        t1 = json.loads(r1.read().decode("utf-8"))["tab"]["id"]
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR)},
    ) as r2:
        t2 = json.loads(r2.read().decode("utf-8"))["tab"]["id"]

    # CHGCAR + ELFCAR = 2 unique grid entries despite 2 tabs referencing CHGCAR
    assert srv.workspace.grid_store.stats()["grid_count"] == 2

    # Run synchronous Bader analysis on tab 1
    with _req(
        base,
        f"/api/tabs/{t1}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "bader", "params": {"method": "ongrid"}, "sync": True},
    ) as ra:
        ares = json.loads(ra.read().decode("utf-8"))
        assert len(ares["tables"]["atoms"]) > 0

    # Force memory governor spill of inactive tabs/grids and verify transparent hydration
    with _req(
        base,
        "/api/memory/budget",
        token=token,
        method="POST",
        body={"budget_mb": 64.0, "force_spill": True},
    ) as rm:
        mem = json.loads(rm.read().decode("utf-8"))
        assert mem["spilled_grids"] >= 1 or len(mem["spilled_tabs"]) >= 1

    # Reactivate tab 1 and verify binary mesh stream + 2D slice work after rehydration
    with _req(base, f"/api/tabs/{t1}/activate", token=token, method="POST") as ract:
        assert json.loads(ract.read().decode("utf-8"))["tab"]["id"] == t1

    with _req(
        base, f"/api/tabs/{t1}/meshes/surface?iso=0.5&preview=1", token=token
    ) as rmsh:
        raw = rmsh.read()
        mb = MeshBuffer.from_binary(raw)
        assert mb.n_triangles > 0

    with _req(
        base, f"/api/tabs/{t1}/slice?h=0&k=0&l=1&offset=0.5&res=24", token=token
    ) as rsl:
        sl = json.loads(rsl.read().decode("utf-8"))
        assert sl["resolution"] == 24

    # Export GLB mesh
    glb_out = tmp_path / "tab.glb"
    with _req(
        base,
        f"/api/tabs/{t1}/export",
        token=token,
        method="POST",
        body={"format": "glb", "filename": str(glb_out)},
    ) as rexp:
        assert json.loads(rexp.read().decode("utf-8"))["format"] == "glb"
    assert glb_out.exists() and glb_out.stat().st_size > 100

    # Save and reload .bkit workspace
    bkit_path = tmp_path / "session.bkit"
    with _req(
        base,
        "/api/workspace/save",
        token=token,
        method="POST",
        body={"filename": str(bkit_path)},
    ) as rs:
        assert Path(json.loads(rs.read().decode("utf-8"))["path"]).exists()

    with _req(base, f"/api/tabs/{t1}", token=token, method="DELETE"):
        pass
    with _req(base, f"/api/tabs/{t2}", token=token, method="DELETE"):
        pass
    assert srv.workspace.list_tabs()["tabs"] == []

    with _req(
        base,
        "/api/workspace/load",
        token=token,
        method="POST",
        body={"filename": str(bkit_path)},
    ) as rl:
        loaded = json.loads(rl.read().decode("utf-8"))
        assert len(loaded["restored_tabs"]) == 2
        # Console history saved & restored with .bkit project (including tables & slices!)
        assert len(loaded["console_log"]) >= 2
        an_entries = [e for e in loaded["console_log"] if e["kind"] == "analysis"]
        sl_entries = [e for e in loaded["console_log"] if e["kind"] == "slice"]
        assert an_entries and "atoms" in an_entries[0].get("tables", {})
        assert sl_entries and "values" in sl_entries[0].get("payload", {})


def test_settings_fs_list_and_profile(live_server, tmp_path, monkeypatch):
    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    # Rigid settings get/patch (no plot roughness/color defaults)
    with _req(base, "/api/settings", token=token) as rs:
        cfg = json.loads(rs.read().decode("utf-8"))
        assert "themeMode" in cfg and "maxRamMb" in cfg
        assert "defaultSurfaceRoughness" not in cfg
        assert "qePath" in cfg and "gpawPath" in cfg
    with _req(
        base,
        "/api/settings",
        token=token,
        method="PATCH",
        body={
            "themeMode": "Nord",
            "fontScale": "large",
            "customThemes": {"TestTheme": {"dark": True, "bg": "#111111"}},
            "customColormaps": {
                "TestMap": {
                    "type": "Custom",
                    "stops": [[0, [0, 0, 0]], [1, [255, 255, 255]]],
                }
            },
        },
    ) as rp:
        upd = json.loads(rp.read().decode("utf-8"))
        assert upd["themeMode"] == "Nord" and upd["fontScale"] == "large"
        assert "TestTheme" in upd["customThemes"]
        assert "TestMap" in upd["customColormaps"]

    # Local filesystem browser requires auth and lists directories/files
    with pytest.raises(HTTPError) as exc:
        _req(base, "/api/fs/list")
    assert exc.value.code == 401
    with _req(
        base,
        f"/api/fs/list?path={TEST_FOLDER}",
        token=token,
    ) as rf:
        listing = json.loads(rf.read().decode("utf-8"))
        names = [e["name"] for e in listing["entries"]]
        assert "CHGCAR" in names

    # 1D bond profile endpoint (also writes profile entry to console)
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR)},
    ) as rt:
        tid = json.loads(rt.read().decode("utf-8"))["tab"]["id"]
    with _req(
        base, f"/api/tabs/{tid}/profile?site0=0&site1=1&n=20", token=token
    ) as rpr:
        prof = json.loads(rpr.read().decode("utf-8"))
        assert len(prof["distances"]) == 20 and len(prof["values"]) == 20
        assert prof["distance_total"] > 0
    with _req(base, "/api/console", token=token) as rc:
        entries = json.loads(rc.read().decode("utf-8"))["entries"]
        assert any(
            e["kind"] == "profile" and "values" in e.get("payload", {}) for e in entries
        )


def test_image_export_and_dft_key_paths(live_server, tmp_path, monkeypatch):
    import base64
    from io import BytesIO

    from PIL import Image

    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "bkhome"))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.delenv("PMG_MAPI_KEY", raising=False)

    # Create a tiny test PNG data URL
    buf = BytesIO()
    Image.new("RGBA", (16, 12), (40, 120, 220, 200)).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    for fmt in ("png", "jpeg", "webp", "tiff", "bmp", "svg"):
        with _req(
            base,
            "/api/export/image",
            token=token,
            method="POST",
            body={"data_url": data_url, "format": fmt},
        ) as resp:
            raw = resp.read()
            assert len(raw) > 20
            if fmt == "svg":
                assert b"<svg" in raw

    saved_jpg = tmp_path / "out_img"
    with _req(
        base,
        "/api/export/image",
        token=token,
        method="POST",
        body={
            "data_url": data_url,
            "format": "jpeg",
            "filename": str(saved_jpg),
            "background": "#101010",
        },
    ) as resp:
        info = json.loads(resp.read().decode("utf-8"))
        assert Path(info["path"]).is_file() and info["format"] == "jpg"

    # MP key lifecycle: auto-save, never leaked via /api/settings, deletable via DELETE
    secret_val = "TEST_MP_SECRET_XYZ_123"
    with _req(
        base,
        "/api/dft/mp-key",
        token=token,
        method="POST",
        body={"api_key": secret_val},
    ) as resp:
        assert json.loads(resp.read().decode("utf-8"))["configured"] is True

    with _req(base, "/api/settings", token=token) as rs:
        raw_settings = rs.read().decode("utf-8")
        assert secret_val not in raw_settings
        parsed = json.loads(raw_settings)
        assert parsed["mpApiKeyConfigured"] is True

    with _req(base, "/api/settings/mp-key", token=token, method="DELETE") as rdel:
        dinfo = json.loads(rdel.read().decode("utf-8"))
        assert dinfo["deleted"] is True and dinfo["configured"] is False

    # Custom DFT executable path saved to settings and reflected in /api/dft/status
    fake_pw = tmp_path / "pw.x"
    fake_pp = tmp_path / "pp.x"
    fake_pw.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_pp.write_text("#!/bin/sh\n", encoding="utf-8")
    with _req(
        base,
        "/api/dft/engine-path",
        token=token,
        method="POST",
        body={"engine": "qe", "path": str(fake_pw)},
    ) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        assert res["settings"]["qePath"] == str(fake_pw)
        assert res["status"]["qe"]["installed"] is True
        assert res["status"]["qe"]["pw_x"] == str(fake_pw)
        assert res["status"]["qe"]["pp_x"] == str(fake_pp)


def test_grid_op_auto_opens_tab_new_settings_and_table_export(
    live_server, tmp_path, monkeypatch
):
    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    # New rigid UI settings: colorScheme, lightTheme, darkTheme, sidebarSide, shortcuts
    with _req(
        base,
        "/api/settings",
        token=token,
        method="PATCH",
        body={
            "colorScheme": "light",
            "lightTheme": "Solarized Light",
            "darkTheme": "Nord",
            "sidebarSide": "right",
            "sidebarCollapsed": True,
            "shortcuts": {"resetCamera": "Ctrl+R"},
        },
    ) as rp:
        upd = json.loads(rp.read().decode("utf-8"))
        assert upd["colorScheme"] == "light"
        assert upd["lightTheme"] == "Solarized Light"
        assert upd["darkTheme"] == "Nord"
        assert upd["sidebarSide"] == "right"
        assert upd["sidebarCollapsed"] is True
        assert upd["shortcuts"]["resetCamera"] == "Ctrl+R"
        # Unspecified default shortcuts remain merged
        assert upd["shortcuts"]["openGrid"] == "Ctrl+O"

    # Grid op writes output and auto-opens it in a new tab
    conv_out = tmp_path / "CHGCAR_conv"
    with _req(
        base,
        "/api/grid/op",
        token=token,
        method="POST",
        body={
            "op": "convert",
            "input1": str(TEST_CHGCAR),
            "output": str(conv_out),
            "open_tab": True,
        },
    ) as rg:
        gres = json.loads(rg.read().decode("utf-8"))
        assert conv_out.exists()
        assert len(gres["opened_tabs"]) == 1
        opened_id = gres["opened_tabs"][0]["id"]
        assert gres["workspace"]["active_tab_id"] == opened_id

    # Unified table export endpoint supports csv, tsv, json
    sample_rows = [{"index": 0, "label": "Ca", "charge": 9.0}]
    for fmt in ("csv", "tsv", "json"):
        with _req(
            base,
            "/api/export/table",
            token=token,
            method="POST",
            body={"format": fmt, "rows": sample_rows},
        ) as rexp:
            raw = rexp.read().decode("utf-8")
            assert "Ca" in raw

    # Unit-cell lighting.show_lattice patch (both nested and top-level show_lattice)
    with _req(
        base,
        f"/api/tabs/{opened_id}/scene",
        token=token,
        method="PATCH",
        body={"show_lattice": False},
    ) as rsc:
        sc = json.loads(rsc.read().decode("utf-8"))
        assert sc["lighting"]["show_lattice"] is False
    with _req(
        base,
        f"/api/tabs/{opened_id}/scene",
        token=token,
        method="PATCH",
        body={"lighting": {"show_lattice": True}},
    ) as rsc2:
        sc2 = json.loads(rsc2.read().decode("utf-8"))
        assert sc2["lighting"]["show_lattice"] is True

    # Colormap cap scalars stream with X-Scalar-Min / X-Scalar-Max & full X-Grid-Min/Max headers
    with _req(
        base,
        f"/api/tabs/{opened_id}/meshes/surface?iso=100.0&caps=1&cap_mode=colormap",
        token=token,
    ) as rcap:
        assert rcap.headers.get("X-Scalar-Min") is not None
        assert rcap.headers.get("X-Scalar-Max") is not None
        assert rcap.headers.get("X-Grid-Min") is not None
        assert rcap.headers.get("X-Grid-Max") is not None
        assert float(rcap.headers["X-Grid-Max"]) > float(rcap.headers["X-Grid-Min"])
        mb = MeshBuffer.from_binary(rcap.read())
        assert mb.scalars is not None and len(mb.scalars) == mb.n_vertices
        assert np.any(np.isnan(mb.scalars)) and np.any(np.isfinite(mb.scalars))


def test_dir_scan_potcar_oxidation_and_slice_record_flag(live_server, tmp_path):
    import shutil

    srv, base, token = live_server

    # 1. Directory scanner detects grids in tests/test_files and skips POSCAR / README
    with _req(base, f"/api/fs/scan-dir?path={TEST_FOLDER}", token=token) as resp:
        scan = json.loads(resp.read().decode("utf-8"))
        grid_names = {g["name"] for g in scan["grids"]}
        assert "CHGCAR" in grid_names
        assert "ELFCAR" in grid_names
        assert "CHGCAR.cube" in grid_names
        assert "CHGCAR.hdf5" in grid_names
        assert "POSCAR" not in grid_names
        assert "README.md" not in grid_names

    # 2. Directory with CHGCAR + POTCAR auto-enables oxidation states in Bader
    calc_dir = tmp_path / "calc_ca2n"
    calc_dir.mkdir()
    shutil.copy2(TEST_CHGCAR, calc_dir / "CHGCAR")
    potcar_text = (
        "  PAW_PBE Ca 06Sep2000\n"
        "  TITEL  = PAW_PBE Ca 06Sep2000\n"
        "  POMASS = 40.078; ZVAL   =   10.000    mass and valenz\n"
        " End of Dataset\n"
        "  PAW_PBE N 08Apr2002\n"
        "  TITEL  = PAW_PBE N 08Apr2002\n"
        "  POMASS = 14.001; ZVAL   =    5.000    mass and valenz\n"
        " End of Dataset\n"
    )
    (calc_dir / "POTCAR").write_text(potcar_text, encoding="utf-8")

    with _req(base, f"/api/fs/scan-dir?path={calc_dir}", token=token) as resp:
        scan2 = json.loads(resp.read().decode("utf-8"))
        assert scan2["valence_counts"] == {"Ca": 10.0, "N": 5.0}
        assert Path(scan2["defaults"]["charge_path"]).name == "CHGCAR"

    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": scan2["defaults"]["charge_path"]},
    ) as rop:
        tid = json.loads(rop.read().decode("utf-8"))["tab"]["id"]

    with _req(
        base,
        f"/api/tabs/{tid}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "bader", "params": {"method": "ongrid"}, "sync": True},
    ) as ra:
        ares = json.loads(ra.read().decode("utf-8"))
        assert ares["summary"]["has_oxidation_states"] is True
        assert ares["summary"]["has_morse_graph"] is False
        assert ares["summary"]["total_charge"] == pytest.approx(25.0, abs=1e-2)
        assert all("oxidation_state" in r for r in ares["tables"]["atoms"])

    # 3. Slice record=0 returns topology without writing to console; record=1 logs
    with _req(base, "/api/console", token=token) as rc0:
        n_before = len(json.loads(rc0.read().decode("utf-8"))["entries"])
    with _req(
        base,
        f"/api/tabs/{tid}/slice?h=0&k=0&l=1&offset=0.5&res=32&contours=8&log=1&topo=1&style=bader_bw&record=0",
        token=token,
    ) as rsl:
        sl = json.loads(rsl.read().decode("utf-8"))
        assert sl["style"] == "bader_bw"
        assert sl["log_contours"] is True
        assert len(sl["topology"]["basin_boundaries"]) > 0
    with _req(base, "/api/console", token=token) as rc1:
        assert len(json.loads(rc1.read().decode("utf-8"))["entries"]) == n_before

    with _req(
        base,
        f"/api/tabs/{tid}/slice?h=0&k=0&l=1&offset=0.5&res=32&contours=8&log=1&topo=1&style=color_topo&record=1",
        token=token,
    ) as rsl2:
        assert json.loads(rsl2.read().decode("utf-8"))["style"] == "color_topo"
    with _req(base, "/api/console", token=token) as rc2:
        assert len(json.loads(rc2.read().decode("utf-8"))["entries"]) == n_before + 1


def test_server_voronoi_surface_toggles_and_manifolds(live_server):
    srv, base, token = live_server
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={
            "charge_path": str(TEST_CHGCAR),
            "reference_path": str(TEST_ELFCAR),
        },
    ) as rop:
        tid = json.loads(rop.read().decode("utf-8"))["tab"]["id"]

    # Independent surface & cap toggles
    with _req(
        base, f"/api/tabs/{tid}/meshes/surface?surface=0&caps=1", token=token
    ) as r:
        assert int(r.headers["X-Triangles"]) > 0
        r.read()
    with _req(
        base, f"/api/tabs/{tid}/meshes/surface?surface=1&caps=0", token=token
    ) as r:
        assert int(r.headers["X-Triangles"]) > 0
        r.read()
    with _req(
        base, f"/api/tabs/{tid}/meshes/surface?surface=0&caps=0", token=token
    ) as r:
        assert int(r.headers["X-Triangles"]) == 0
        r.read()

    # Badelf -> Voronoi planes non-empty
    with _req(
        base,
        f"/api/tabs/{tid}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "badelf", "params": {}, "sync": True},
    ) as ra:
        assert ra.status == 200
        ra.read()
    with _req(base, f"/api/tabs/{tid}/meshes/voronoi", token=token) as rv:
        vdata = json.loads(rv.read().decode("utf-8"))
        assert len(vdata["planes"]) > 0
        assert len(vdata["planes"][0]["corners"]) >= 3

    # CriticalPoints -> 2D Morse manifold endpoints
    with _req(
        base,
        f"/api/tabs/{tid}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "critical_points", "params": {}, "sync": True},
    ) as ra:
        ares = json.loads(ra.read().decode("utf-8"))
        assert ares["summary"]["has_manifolds"] is True
    for kind in ("zero_flux", "minima_walls"):
        with _req(
            base, f"/api/tabs/{tid}/meshes/manifold?kind={kind}", token=token
        ) as rm:
            assert int(rm.headers["X-Triangles"]) > 0
            rm.read()


def test_structure_only_tab_fit_atoms_and_viewport_hpc(live_server, tmp_path):
    srv, base, token = live_server
    poscar = (
        "Si\n1.0\n"
        "5.43 0.0 0.0\n0.0 5.43 0.0\n0.0 0.0 5.43\n"
        "Si\n2\nDirect\n"
        "0.0 0.0 0.0\n0.25 0.25 0.25\n"
    )
    with _req(
        base,
        "/api/tabs/open-structure",
        token=token,
        method="POST",
        body={"filename": "POSCAR", "content": poscar},
    ) as ro:
        data = json.loads(ro.read().decode("utf-8"))
        tab = data["tab"]
        tid = tab["id"]
        assert tab["has_grid"] is False
        assert tab["has_structure"] is True
        assert tab["formula"] == "Si"

    # Geometry works on structure-only tabs; surface returns 0 triangles cleanly
    with _req(base, f"/api/tabs/{tid}/geometry/atoms", token=token) as rg:
        geom = json.loads(rg.read().decode("utf-8"))
        assert len(geom["atoms"]) >= 2
    with _req(base, f"/api/tabs/{tid}/meshes/surface", token=token) as rs:
        assert int(rs.headers["X-Triangles"]) == 0
        rs.read()

    # Fit plane to 3 Cartesian points -> (0 0 1) @ 0.5
    with _req(
        base,
        f"/api/tabs/{tid}/slice/fit-atoms",
        token=token,
        method="POST",
        body={"positions": [[0, 0, 2.715], [1, 0, 2.715], [0, 2, 2.715]]},
    ) as rf:
        fit = json.loads(rf.read().decode("utf-8"))
        assert fit["hkl"] in ([0, 0, 1], [0, 0, -1])
        assert fit["offset"] == pytest.approx(0.5, abs=1e-3)

    # Export HPC bundle using active viewport tab_id
    out_dir = tmp_path / "hpc_vp"
    with _req(
        base,
        "/api/dft/export-hpc",
        token=token,
        method="POST",
        body={"tab_id": tid, "out_dir": str(out_dir), "engine": "qe"},
    ) as rh:
        hres = json.loads(rh.read().decode("utf-8"))
        assert Path(hres["out_dir"]).exists()


def test_concurrent_cp_cache_native_picker_job_error_and_settings(
    live_server, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "bkhome"))

    # 1. Open grid + run Bader + hit critical-points concurrently from 4 threads
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR)},
    ) as rop:
        tid = json.loads(rop.read().decode("utf-8"))["tab"]["id"]
    with _req(
        base,
        f"/api/tabs/{tid}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "bader", "params": {"method": "ongrid"}, "sync": True},
    ) as ra:
        assert json.loads(ra.read().decode("utf-8"))["tab"]["id"] == tid

    def _fetch_cp(_):
        with _req(base, f"/api/tabs/{tid}/meshes/critical-points", token=token) as r:
            return json.loads(r.read().decode("utf-8"))

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_fetch_cp, range(4)))
    assert all(r == results[0] for r in results)
    tab = srv.workspace.get_tab(tid, hydrate=False)
    assert tab._cp_cache is not None

    # 2. Clipped slice endpoint with record=0
    with _req(
        base,
        f"/api/tabs/{tid}/slice?h=0&k=0&l=1&offset=0.5&res=32&clip=1&record=0",
        token=token,
    ) as rsl:
        sl = json.loads(rsl.read().decode("utf-8"))
        assert sl["clip_to_cell"] is True
        assert len(sl["clip_polygon"]) >= 3

    # 3. Native OS file/folder picker (mocked)
    picked_dir = tmp_path / "chosen_folder"
    picked_dir.mkdir()
    with patch(
        "baderkit.ui.server.app._pick_native_dialog",
        return_value={"native": True, "cancelled": False, "path": str(picked_dir)},
    ):
        with _req(
            base,
            "/api/fs/pick-native",
            token=token,
            method="POST",
            body={"mode": "dir", "initial_dir": str(tmp_path)},
        ) as rp:
            pdata = json.loads(rp.read().decode("utf-8"))
            assert pdata["native"] is True
            assert pdata["path"] == str(picked_dir)
            assert srv.settings["lastBrowseDir"] == str(picked_dir)

    # 4. Failed background job logs an "error" entry to the console
    def _boom(_report, _cancel):
        raise RuntimeError("Simulated failure")

    job = srv.jobs.submit(kind="dft_run", fn=_boom, tab_id=tid)
    import time

    for _ in range(40):
        rec = srv.jobs.get(job.id)
        if rec and rec.finished_at is not None:
            break
        time.sleep(0.05)
    with _req(base, "/api/console", token=token) as rc:
        entries = json.loads(rc.read().decode("utf-8"))["entries"]
        assert any(
            e["kind"] == "error" and "Simulated failure" in e["text"] for e in entries
        )

    # 5. defaultOutputDir reflected in resolvedDefaultOutputDir
    out_dir = tmp_path / "my_calcs"
    with _req(
        base,
        "/api/settings",
        token=token,
        method="PATCH",
        body={"defaultOutputDir": str(out_dir)},
    ) as rs:
        sdata = json.loads(rs.read().decode("utf-8"))
        assert sdata["defaultOutputDir"] == str(out_dir)
        assert sdata["resolvedDefaultOutputDir"] == str(out_dir)

    # 6. MP offline index status endpoint
    with _req(base, "/api/dft/mp/index/status", token=token) as ri:
        idx = json.loads(ri.read().decode("utf-8"))
        assert "exists" in idx and "count" in idx and "path" in idx


def test_cookie_auth_no_url_token_presets_vasp_and_paged_mp(
    live_server, tmp_path, monkeypatch
):
    from unittest.mock import patch

    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "bkhome"))

    # 1. GET / sets HttpOnly; SameSite=Strict cookie; no token in body/URL
    with urlopen(f"{base}/", timeout=10) as r:
        set_cookie = r.headers.get("Set-Cookie") or ""
        assert f"baderkit_session={token}" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=Strict" in set_cookie

    # 2. Session cookie authenticates protected API routes
    req_cookie = Request(
        f"{base}/api/tabs", headers={"Cookie": f"baderkit_session={token}"}
    )
    with urlopen(req_cookie, timeout=10) as rc:
        assert "tabs" in json.loads(rc.read().decode("utf-8"))

    # 3. ?token= query param is REJECTED (401)
    with pytest.raises(HTTPError) as exc:
        urlopen(f"{base}/api/tabs?token={token}", timeout=10)
    assert exc.value.code == 401

    # 4. GET /api/dft/presets returns all 5 built-in presets
    with _req(base, "/api/dft/presets", token=token) as rp:
        presets = json.loads(rp.read().decode("utf-8"))["presets"]
        names = {p["name"] for p in presets}
        assert names == {"efficiency", "fast", "accurate", "metal", "insulator"}

    # 5. POST /api/dft/engine-path supports vasp + potcar_dir
    fake_vasp = tmp_path / "vasp_std"
    fake_vasp.write_text("#!/bin/sh\n", encoding="utf-8")
    pot_dir = tmp_path / "potpaw_PBE"
    pot_dir.mkdir()
    with _req(
        base,
        "/api/dft/engine-path",
        token=token,
        method="POST",
        body={"engine": "vasp", "path": str(fake_vasp), "potcar_dir": str(pot_dir)},
    ) as rv:
        vdata = json.loads(rv.read().decode("utf-8"))
        assert vdata["settings"]["vaspPath"] == str(fake_vasp)
        assert vdata["settings"]["vaspPotcarDir"] == str(pot_dir)
        assert vdata["status"]["vasp"]["installed"] is True
        assert vdata["status"]["vasp"]["potcar_configured"] is True

    # 6. POST /api/dft/mp/search returns paginated schema
    fake_paged = {
        "results": [
            {"material_id": "mp-149", "formula_pretty": "Si", "spacegroup": "Fd-3m"}
        ],
        "total": 42,
        "page": 2,
        "per_page": 15,
        "pages": 3,
        "source": "offline",
    }
    with patch("baderkit.dft.mp_index.search_materials_fast", return_value=fake_paged):
        with _req(
            base,
            "/api/dft/mp/search",
            token=token,
            method="POST",
            body={"query": "Si", "page": 2, "per_page": 15},
        ) as rm:
            mres = json.loads(rm.read().decode("utf-8"))
            assert mres["total"] == 42
            assert mres["page"] == 2
            assert mres["pages"] == 3


def test_custom_dft_presets_units_and_batch_hpc_export(
    live_server, tmp_path, monkeypatch
):
    from unittest.mock import patch

    from pymatgen.core import Lattice, Structure

    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "bkhome"))

    # 1. Unit settings persisted in /api/settings
    with _req(
        base,
        "/api/settings",
        token=token,
        method="PATCH",
        body={"dftEnergyUnit": "Ry", "dftKspacingUnit": "1/Bohr"},
    ) as rs:
        sd = json.loads(rs.read().decode("utf-8"))
        assert sd["dftEnergyUnit"] == "Ry"
        assert sd["dftKspacingUnit"] == "1/Bohr"

    # 2. Custom DFT preset CRUD + set default
    with _req(
        base,
        "/api/dft/presets/custom",
        token=token,
        method="POST",
        body={
            "name": "MyFast",
            "settings": {
                "energy_unit": "Ry",
                "ecutwfc": 42.0,
                "smearing_type": "gauss",
            },
            "set_default": True,
        },
    ) as rc:
        cd = json.loads(rc.read().decode("utf-8"))
        assert "MyFast" in cd["custom_presets"]
        assert cd["default_preset"] == "MyFast"

    with _req(base, "/api/dft/presets", token=token) as rg:
        gd = json.loads(rg.read().decode("utf-8"))
        assert "MyFast" in gd["custom_presets"]
        assert gd["default_preset"] == "MyFast"

    with _req(
        base,
        "/api/dft/presets/default",
        token=token,
        method="POST",
        body={"name": "accurate"},
    ) as rdef:
        assert json.loads(rdef.read().decode("utf-8"))["default_preset"] == "accurate"

    with _req(
        base,
        "/api/dft/presets/custom/MyFast",
        token=token,
        method="DELETE",
    ) as rdel:
        dd = json.loads(rdel.read().decode("utf-8"))
        assert "MyFast" not in dd["custom_presets"]

    # 3. Multi-structure batch HPC export creates per-structure subdirectories
    fake_struct = Structure(
        Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )
    out_root = tmp_path / "batch_hpc"
    with patch("baderkit.dft.mp_client.fetch_structure", return_value=fake_struct):
        with _req(
            base,
            "/api/dft/export-hpc",
            token=token,
            method="POST",
            body={
                "material_ids": ["mp-149", "mp-150"],
                "out_dir": str(out_root),
                "engine": "qe",
                "preset": "efficiency",
            },
        ) as rb:
            bd = json.loads(rb.read().decode("utf-8"))
            assert len(bd["out_dirs"]) == 2
            for d in bd["out_dirs"]:
                assert (Path(d) / "pw.in").is_file()


def test_mp_keyring_isolation_structure_upload_and_mixed_batch(
    live_server, tmp_path, monkeypatch
):
    from unittest.mock import patch

    from pymatgen.core import Lattice, Structure

    from baderkit.dft import config as dft_cfg

    srv, base, token = live_server
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "bkhome"))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.delenv("PMG_MAPI_KEY", raising=False)

    # 1. With BADERKIT_HOME set, keyring must NOT be called at all
    assert dft_cfg._use_keyring() is False
    with (
        patch("keyring.set_password") as m_set,
        patch("keyring.get_password") as m_get,
        patch("keyring.delete_password") as m_del,
    ):
        dft_cfg.save_mp_api_key("isolated-key-123")
        assert dft_cfg.get_mp_api_key() == "isolated-key-123"
        assert dft_cfg.get_mp_api_key_source() == "saved"
        assert dft_cfg.delete_mp_api_key() is True
        assert dft_cfg.get_mp_api_key() is None
        m_set.assert_not_called()
        m_get.assert_not_called()
        m_del.assert_not_called()

    # 2. POST /api/dft/structures/parse accepts uploaded POSCAR text and JSON
    si = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    with _req(
        base,
        "/api/dft/structures/parse",
        token=token,
        method="POST",
        body={"filename": "Si_POSCAR", "content": si.to(fmt="poscar")},
    ) as rp:
        parsed = json.loads(rp.read().decode("utf-8"))
        assert parsed["label"] == "Si_POSCAR"
        assert parsed["formula"] == "Si"
        assert parsed["nsites"] == 2

    # 3. POST /api/dft/export-hpc accepts mixed items (MP ID + uploaded structure)
    out_root = tmp_path / "mixed_hpc"
    with patch("baderkit.dft.mp_client.fetch_structure", return_value=si):
        with _req(
            base,
            "/api/dft/export-hpc",
            token=token,
            method="POST",
            body={
                "items": [
                    {"material_id": "mp-149", "label": "mp-149"},
                    {"structure": parsed["structure"], "label": "Si_POSCAR"},
                ],
                "out_dir": str(out_root),
                "engine": "qe",
                "preset": "efficiency",
            },
        ) as rm:
            mres = json.loads(rm.read().decode("utf-8"))
            assert len(mres["out_dirs"]) == 2
            for d in mres["out_dirs"]:
                assert (Path(d) / "pw.in").is_file()


def test_favicon_transform_grid_auto_output_and_hpc_console(live_server, tmp_path):
    srv, base, token = live_server

    # 1. Favicon & logo asset served without auth
    for url_path in ("/favicon.ico", "/static/logo_icon.svg"):
        with _req(base, url_path) as rf:
            assert rf.status == 200
            body = rf.read().decode("utf-8")
            assert "<svg" in body
            assert "polygon" in body

    # 2. Open Ca2N CHGCAR and transform primitive -> conventional
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR)},
    ) as ro:
        tab_id = json.loads(ro.read().decode("utf-8"))["tab"]["id"]

    with _req(
        base,
        f"/api/tabs/{tab_id}/transform",
        token=token,
        method="POST",
        body={"mode": "conventional"},
    ) as rt:
        tres = json.loads(rt.read().decode("utf-8"))
        assert tres["info"]["nsites"] == 9
        assert tres["info"]["vol_ratio"] == pytest.approx(3.0, rel=1e-3)
        assert tres["tab"]["id"] != tab_id

    # 3. /api/grid/op auto-generates output path when omitted
    import shutil

    local_chg = tmp_path / "CHGCAR"
    shutil.copy2(TEST_CHGCAR, local_chg)
    with _req(
        base,
        "/api/grid/op",
        token=token,
        method="POST",
        body={"op": "regrid", "input1": str(local_chg), "new_shape": [16, 16, 16]},
    ) as rg:
        gres = json.loads(rg.read().decode("utf-8"))
        out_p = Path(gres["output"])
        assert out_p.is_file()
        assert out_p.parent == tmp_path

    # 4. /api/dft/export-hpc records a console entry
    before_len = len(srv.workspace.get_console())
    with _req(
        base,
        "/api/dft/export-hpc",
        token=token,
        method="POST",
        body={
            "tab_id": tab_id,
            "out_dir": str(tmp_path / "hpc_log"),
            "engine": "qe",
            "preset": "efficiency",
        },
    ) as rh:
        assert rh.status == 200
    after_log = srv.workspace.get_console()
    assert len(after_log) > before_len
    assert any(
        "Exported Inputs" in str(e.get("title", "")) for e in after_log[before_len:]
    )


def test_elf_radii_summary_and_tab_grids_manager(live_server):
    _, base, token = live_server

    # 1. Open CHGCAR only (no reference yet), then attach ELFCAR via POST /api/tabs/{id}/grids
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR)},
    ) as ro:
        tab = json.loads(ro.read().decode("utf-8"))["tab"]
        tab_id = tab["id"]
        assert tab["grids"]["charge_grid"]["name"] == "CHGCAR"

    with _req(
        base,
        f"/api/tabs/{tab_id}/grids",
        token=token,
        method="POST",
        body={"role": "reference_grid", "path": str(TEST_ELFCAR)},
    ) as rg:
        updated = json.loads(rg.read().decode("utf-8"))["tab"]
        assert updated["grids"]["reference_grid"]["name"] == "ELFCAR"

    # 2. Run elf_radii synchronously via backend helper -> summary & tables populated
    tab_obj = _get_tab_from_server(base, token, tab_id)
    assert tab_obj["grids"]["reference_grid"]["name"] == "ELFCAR"

    with _req(
        base,
        f"/api/tabs/{tab_id}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "elf_radii", "params": {}},
    ) as ra:
        job_id = json.loads(ra.read().decode("utf-8"))["job"]["id"]

    import time

    for _ in range(120):
        with _req(base, "/api/jobs", token=token) as rj:
            jobs = json.loads(rj.read().decode("utf-8"))["jobs"]
        st = next((j for j in jobs if j["id"] == job_id), None)
        if st and st["status"] in ("completed", "failed"):
            assert st["status"] == "completed", st.get("error")
            break
        time.sleep(0.25)
    else:
        pytest.fail("elf_radii job timed out")

    with _req(base, f"/api/tabs/{tab_id}/results", token=token) as rr:
        res = json.loads(rr.read().decode("utf-8"))
        assert res["summary"]["n_atoms"] == 3
        assert res["summary"]["n_bonds"] > 0
        assert res["summary"]["mean_atom_radius"] > 0
        assert len(res["tables"]["atom_radii"]) == 3
        assert len(res["tables"]["bond_radii"]) > 0

    # 3. Clear optional reference_grid -> falls back to charge_grid
    with _req(
        base,
        f"/api/tabs/{tab_id}/grids",
        token=token,
        method="POST",
        body={"role": "reference_grid", "path": None},
    ) as rc:
        cleared = json.loads(rc.read().decode("utf-8"))["tab"]
        assert cleared["grids"]["reference_grid"]["name"] == "CHGCAR"


def _get_tab_from_server(base: str, token: str, tab_id: str) -> dict:
    with _req(base, "/api/tabs", token=token) as rt:
        tabs = json.loads(rt.read().decode("utf-8"))["tabs"]
    return next(t for t in tabs if t["id"] == tab_id)


def test_suppress_elf_ref_warning_setting_persists(live_server, tmp_path, monkeypatch):
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "home"))
    _, base, token = live_server
    with _req(base, "/api/settings", token=token) as rg:
        cfg0 = json.loads(rg.read().decode("utf-8"))
        assert cfg0["suppressElfRefWarning"] is False
    with _req(
        base,
        "/api/settings",
        token=token,
        method="PATCH",
        body={"suppressElfRefWarning": True},
    ) as rp:
        cfg1 = json.loads(rp.read().decode("utf-8"))
        assert cfg1["suppressElfRefWarning"] is True
    with _req(base, "/api/settings/reset", token=token, method="POST", body={}) as rr:
        cfg2 = json.loads(rr.read().decode("utf-8"))
        assert cfg2["suppressElfRefWarning"] is False


def test_badelf_selection_modes_and_feature_mask(live_server):
    _, base, token = live_server
    with _req(
        base,
        "/api/tabs/open",
        token=token,
        method="POST",
        body={"charge_path": str(TEST_CHGCAR), "reference_path": str(TEST_ELFCAR)},
    ) as ro:
        tab_id = json.loads(ro.read().decode("utf-8"))["tab"]["id"]

    with _req(
        base,
        f"/api/tabs/{tab_id}/analyze",
        token=token,
        method="POST",
        body={"analysis_type": "badelf", "params": {}},
    ) as ra:
        job_id = json.loads(ra.read().decode("utf-8"))["job"]["id"]

    import time

    for _ in range(120):
        with _req(base, "/api/jobs", token=token) as rj:
            jobs = json.loads(rj.read().decode("utf-8"))["jobs"]
        st = next((j for j in jobs if j["id"] == job_id), None)
        if st and st["status"] in ("completed", "failed"):
            assert st["status"] == "completed", st.get("error")
            break
        time.sleep(0.25)
    else:
        pytest.fail("badelf job timed out")

    # BadELF must expose atoms, basins, AND features tables
    with _req(base, f"/api/tabs/{tab_id}/results", token=token) as rr:
        tables = json.loads(rr.read().decode("utf-8"))["tables"]
        assert len(tables["atoms"]) > 0
        assert len(tables["basins"]) > 0
        assert len(tables["features"]) == 3

    def _surf_tris():
        with _req(base, f"/api/tabs/{tab_id}/meshes/surface", token=token) as rm:
            return int(rm.headers["X-Triangles"])

    all_tris = _surf_tris()
    assert all_tris > 0

    # Filter by single chemical feature (index 0)
    with _req(
        base,
        f"/api/tabs/{tab_id}/scene",
        token=token,
        method="PATCH",
        body={"basin_mode": "feature", "visible_features": [0]},
    ) as rp:
        assert rp.status == 200
    feat0_tris = _surf_tris()
    assert 0 < feat0_tris < all_tris

    # Empty visible_features list hides all (None button behavior)
    with _req(
        base,
        f"/api/tabs/{tab_id}/scene",
        token=token,
        method="PATCH",
        body={"basin_mode": "feature", "visible_features": []},
    ) as rp:
        assert rp.status == 200
    assert _surf_tris() == 0

    # Back to unfiltered "all"
    with _req(
        base,
        f"/api/tabs/{tab_id}/scene",
        token=token,
        method="PATCH",
        body={"basin_mode": "all"},
    ) as rp:
        assert rp.status == 200
    assert _surf_tris() == all_tris
