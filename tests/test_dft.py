# -*- coding: utf-8 -*-
"""Unit tests for the optional Materials Project + QE/GPAW DFT automation module."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pymatgen.core import Lattice, Structure

from baderkit.dft import (
    estimate_resources,
    export_hpc_bundle,
    fetch_structure,
    get_engine_status,
    run_automated_analysis,
    run_dft_calculation,
    search_materials,
)
from baderkit.dft.runners.qe import QuantumEspressoRunner, parse_qe_scf_energies

TEST_FOLDER = Path(__file__).parent / "test_files"
TEST_CHGCAR = TEST_FOLDER / "CHGCAR"
TEST_ELFCAR = TEST_FOLDER / "ELFCAR"


def _mock_structure():
    return Structure(
        Lattice.cubic(5.43),
        ["Si", "Si"],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )


def test_mp_search_and_fetch_structure_mocked():
    fake_search = {
        "data": [
            {
                "material_id": "mp-149",
                "formula_pretty": "Si",
                "symmetry": {"symbol": "Fd-3m", "crystal_system": "Cubic"},
                "band_gap": 0.61,
                "energy_above_hull": 0.0,
                "nsites": 2,
                "volume": 40.0,
            }
        ]
    }
    fake_struct = {
        "data": [{"material_id": "mp-149", "structure": _mock_structure().as_dict()}]
    }

    with patch(
        "baderkit.dft.mp_client._mp_get", side_effect=[fake_search, fake_struct]
    ):
        hits = search_materials("Si", api_key="dummy-key")
        assert len(hits) == 1 and hits[0]["material_id"] == "mp-149"
        s = fetch_structure("mp-149", api_key="dummy-key")
        assert s.composition.reduced_formula == "Si"
        assert len(s) == 2


def test_qe_inputs_and_scf_parser(tmp_path):
    s = _make_struct = _mock_structure()
    runner = QuantumEspressoRunner()
    wd = runner.write_inputs(s, tmp_path / "qe_bundle", preset="efficiency")
    pw = (wd / "pw.in").read_text(encoding="utf-8")
    assert "calculation = 'scf'" in pw
    assert "Si" in pw
    assert "plot_num = 0" in (wd / "pp_pseudo.in").read_text(encoding="utf-8")
    assert "plot_num = 17" in (wd / "pp_ae.in").read_text(encoding="utf-8")
    assert "plot_num = 8" in (wd / "pp_elf.in").read_text(encoding="utf-8")
    assert "charge_pseudo.cube" in (wd / "submit.slurm").read_text(encoding="utf-8")

    energies = parse_qe_scf_energies(
        "!    total energy              =     -15.84210000 Ry\n"
    )
    assert len(energies) == 1 and energies[0] == pytest.approx(
        -15.8421 * 13.605693122994
    )


def test_gpaw_hpc_bundle_and_resource_estimator(tmp_path):
    s = _mock_structure()
    est = estimate_resources(s, preset="efficiency", engine="gpaw")
    assert est["preset"] == "efficiency"
    assert est["recommend_hpc"] is False

    wd = export_hpc_bundle(
        s, tmp_path / "gpaw_bundle", engine="gpaw", preset="efficiency"
    )
    script = (wd / "run_gpaw.py").read_text(encoding="utf-8")
    assert "get_pseudo_density" in script
    assert "get_all_electron_density(gridrefinement=4)" in script
    assert "gpaw.elf" in script


def test_engine_status_shape():
    st = get_engine_status()
    assert "qe" in st and "gpaw" in st
    assert "sssp_efficiency_installed" in st["qe"]


def test_pipeline_uses_pseudo_charge_and_ae_reference(tmp_path):
    """Verify Henkelman convention: charge_grid=pseudo, reference_grid=AE for Bader."""
    from baderkit.dft.runners.base import DftJobResult

    fake_res = DftJobResult(
        engine="qe",
        workdir=tmp_path,
        pseudo_charge_path=TEST_CHGCAR,
        ae_charge_path=TEST_CHGCAR,
        elf_path=TEST_ELFCAR,
        final_energy_ev=-10.0,
    )
    with patch.object(QuantumEspressoRunner, "run", return_value=fake_res):
        out = run_automated_analysis(
            structure=_mock_structure(),
            engine="qe",
            preset="efficiency",
            analysis_type="bader",
            workdir=tmp_path,
            method="ongrid",
        )
    assert out.analysis.charge_grid is out.pseudo_charge_grid
    assert out.analysis.total_charge_grid is out.ae_charge_grid
    assert out.analysis.reference_grid is out.ae_charge_grid
    assert len(out.analysis.atom_charges) > 0


def test_run_dft_calculation_skips_bader(tmp_path):
    """Verify run_dft_calculation returns charge & ELF grids without running Bader."""
    from baderkit.dft.runners.base import DftJobResult

    fake_res = DftJobResult(
        engine="qe",
        workdir=tmp_path,
        pseudo_charge_path=TEST_CHGCAR,
        ae_charge_path=TEST_CHGCAR,
        elf_path=TEST_ELFCAR,
        final_energy_ev=-12.34,
    )
    with patch.object(QuantumEspressoRunner, "run", return_value=fake_res):
        res = run_dft_calculation(
            structure=_mock_structure(),
            engine="qe",
            preset="efficiency",
            workdir=tmp_path,
        )
    assert res.formula == "Si"
    assert res.pseudo_charge_grid is not None
    assert res.ae_charge_grid is not None
    assert res.elf_grid is not None
    assert res.dft_result.final_energy_ev == pytest.approx(-12.34)
    assert not hasattr(res, "analysis")


def test_fetch_structure_core_fallback():
    core_payload = {
        "data": [{"material_id": "mp-149", "structure": _mock_structure().as_dict()}]
    }

    def _fake_get(endpoint, params, api_key=None):
        if endpoint == "/materials/summary/":
            raise RuntimeError("summary unavailable")
        if endpoint == "/materials/core/" and params.get("material_ids") == "mp-149":
            return core_payload
        raise AssertionError(f"Unexpected endpoint: {endpoint} ({params})")

    with patch("baderkit.dft.mp_client._mp_get", side_effect=_fake_get):
        s = fetch_structure("mp-149", api_key="dummy-key")
        assert s.composition.reduced_formula == "Si"
        assert len(s) == 2


def test_mp_offline_index_and_fast_search(tmp_path):
    from baderkit.dft.mp_index import (
        build_mp_index,
        check_index_updates,
        get_index_status,
        search_local_index,
        search_materials_fast,
        upsert_materials,
    )

    db = tmp_path / "mp_index.sqlite"
    assert get_index_status(db)["exists"] is False

    rows = [
        {
            "material_id": "mp-149",
            "formula_pretty": "Si",
            "chemsys": "Si",
            "symmetry": {"symbol": "Fd-3m", "crystal_system": "Cubic"},
            "band_gap": 0.61,
            "energy_above_hull": 0.0,
            "nsites": 2,
            "volume": 40.0,
            "last_updated": "2026-01-01T00:00:00",
        },
        {
            "material_id": "mp-10254",
            "formula_pretty": "Ca2N",
            "chemsys": "Ca-N",
            "symmetry": {"symbol": "R-3m", "crystal_system": "Trigonal"},
            "band_gap": 0.0,
            "energy_above_hull": 0.0,
            "nsites": 3,
            "volume": 72.0,
            "last_updated": "2026-02-01T00:00:00",
        },
    ]
    assert upsert_materials(rows, path=db) == 2
    st = get_index_status(db)
    assert st["exists"] is True and st["count"] == 2

    # Instant offline searches by MP-ID, formula, and unsorted chemsys
    assert search_local_index("MP-149", path=db)[0]["formula_pretty"] == "Si"
    assert search_local_index("Ca2N", path=db)[0]["material_id"] == "mp-10254"
    assert search_local_index("N-Ca", path=db)[0]["material_id"] == "mp-10254"

    # search_materials_fast uses offline index without hitting network
    with patch("baderkit.dft.mp_index.search_materials_paged") as mock_live:
        out = search_materials_fast("Ca2N", path=db)
        assert out["source"] == "offline"
        assert len(out["results"]) == 1
        mock_live.assert_not_called()

    # Check update detection vs remote metadata
    with patch(
        "baderkit.dft.mp_index._mp_get",
        return_value={
            "meta": {"total_doc": 5},
            "data": [
                {"material_id": "mp-99999", "last_updated": "2026-03-01T00:00:00"}
            ],
        },
    ):
        chk = check_index_updates(api_key="dummy", path=db)
        assert chk["update_available"] is True
        assert chk["remote_total"] == 5

    # Mocked paginated build_mp_index
    with patch(
        "baderkit.dft.mp_index._mp_get",
        return_value={"meta": {"total_doc": 2}, "data": rows},
    ):
        built = build_mp_index(api_key="dummy", max_entries=100, page_size=50, path=db)
        assert built["count"] == 2
        assert built["built_at"] is not None


def test_mp_id_regex_pagination_filters_and_update_check(tmp_path):
    from baderkit.dft.mp_client import _MP_ID_RE
    from baderkit.dft.mp_index import (
        build_mp_index,
        check_index_updates,
        search_local_index_paged,
        upsert_materials,
    )

    # Alphanumeric and mvc MP IDs accepted
    assert _MP_ID_RE.match("mp-aaaaadzi")
    assert _MP_ID_RE.match("MP-149")
    assert _MP_ID_RE.match("mvc-12345")

    db = tmp_path / "mp_paged.sqlite"
    rows = [
        {
            "material_id": "mp-1",
            "formula_pretty": "Si",
            "chemsys": "Si",
            "symmetry": {"symbol": "Fd-3m", "crystal_system": "Cubic"},
            "band_gap": 0.6,
            "energy_above_hull": 0.0,
            "nsites": 2,
            "volume": 40.0,
        },
        {
            "material_id": "mp-2",
            "formula_pretty": "PbO",
            "chemsys": "O-Pb",
            "symmetry": {"symbol": "P4/nmm", "crystal_system": "Tetragonal"},
            "band_gap": 1.9,
            "energy_above_hull": 0.02,
            "nsites": 4,
            "volume": 80.0,
        },
        {
            "material_id": "mp-3",
            "formula_pretty": "Ca2N",
            "chemsys": "Ca-N",
            "symmetry": {"symbol": "R-3m", "crystal_system": "Trigonal"},
            "band_gap": 0.0,
            "energy_above_hull": 0.05,
            "nsites": 3,
            "volume": 72.0,
        },
    ]
    upsert_materials(rows, path=db)

    # Filters: exclude Pb, e_hull <= 0.03, band_gap >= 0.5 -> only Si
    fres = search_local_index_paged(
        exclude_elements=["Pb"],
        energy_above_hull_max=0.03,
        band_gap_min=0.5,
        path=db,
    )
    assert fres["total"] == 1 and fres["results"][0]["formula_pretty"] == "Si"

    # Crystal system + pagination
    p1 = search_local_index_paged(page=1, per_page=2, path=db)
    p2 = search_local_index_paged(page=2, per_page=2, path=db)
    assert p1["total"] == 3 and p1["pages"] == 2
    assert len(p1["results"]) == 2 and len(p2["results"]) == 1

    # build_mp_index uses _per_page + _page and NEVER mixes _limit
    seen_params = []

    def _fake_build(endpoint, params, api_key=None, **_kwargs):
        seen_params.append(dict(params))
        return {
            "meta": {"total_doc": 3, "api_version": "0.88.5"},
            "data": rows if params["_page"] == 1 else [],
        }

    with patch("baderkit.dft.mp_index._mp_get", side_effect=_fake_build):
        build_mp_index(api_key="dummy", max_entries=0, page_size=1000, path=db)
    assert "_per_page" in seen_params[0] and "_page" in seen_params[0]
    assert "_limit" not in seen_params[0]

    # check_index_updates NEVER passes _sort_fields=-last_updated
    check_params = []

    def _fake_check(endpoint, params, api_key=None):
        check_params.append(dict(params))
        return {"meta": {"total_doc": 10, "api_version": "0.88.5"}, "data": []}

    with patch("baderkit.dft.mp_index._mp_get", side_effect=_fake_check):
        chk = check_index_updates(api_key="dummy", path=db)
    assert "_sort_fields" not in check_params[0]
    assert chk["update_available"] is True


def test_presets_units_vasp_runner_and_qe_fallback(tmp_path, monkeypatch):
    from baderkit.dft import (
        DFT_PRESETS,
        convert_energy,
        convert_kspacing,
        resolve_dft_settings,
    )
    from baderkit.dft.runners.vasp import VaspRunner

    assert {"fast", "efficiency", "accurate", "metal", "insulator"} <= set(DFT_PRESETS)

    # Unit conversions round-trip accurately
    assert convert_energy(
        convert_energy(520.0, "eV", "Ry"), "Ry", "eV"
    ) == pytest.approx(520.0)
    assert convert_energy(convert_energy(1.0, "Ha", "eV"), "eV", "Ha") == pytest.approx(
        1.0
    )
    assert convert_kspacing(
        convert_kspacing(0.25, "1/A", "1/Bohr"), "1/Bohr", "1/A"
    ) == pytest.approx(0.25)

    cfg = resolve_dft_settings(
        "metal",
        {
            "energy_unit": "Ry",
            "kspacing_unit": "1/Bohr",
            "ecutwfc": 50.0,
            "kspacing": 0.1,
            "spin_polarized": True,
            "compute_elf": False,
        },
    )
    assert cfg["ecutwfc_ry"] == pytest.approx(50.0)
    assert cfg["spin_polarized"] is True
    assert cfg["compute_elf"] is False

    # VaspRunner writes INCAR/POSCAR/KPOINTS and assembles POTCAR from vaspPotcarDir
    pot_root = tmp_path / "potpaw"
    (pot_root / "Si").mkdir(parents=True)
    (pot_root / "Si" / "POTCAR").write_text("MOCK_SI_POTCAR\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    from baderkit.ui.server.settings import save_settings

    save_settings({"vaspPotcarDir": str(pot_root)})

    vwd = VaspRunner().write_inputs(
        _mock_structure(),
        tmp_path / "vasp_job",
        preset="metal",
        dft_settings={"energy_unit": "eV", "ecutwfc": 550.0, "spin_polarized": True},
    )
    incar = (vwd / "INCAR").read_text(encoding="utf-8")
    assert "ENCUT = 550.0" in incar
    assert "LAECHG = .TRUE." in incar
    assert "ISPIN = 2" in incar
    assert (vwd / "POSCAR").is_file()
    assert (vwd / "KPOINTS").is_file()
    assert "MOCK_SI_POTCAR" in (vwd / "POTCAR").read_text(encoding="utf-8")

    # QE custom dft_settings and pp_ae plot_num=17 -> plot_num=21 fallback
    runner = QuantumEspressoRunner()
    pw = runner.generate_pw_input(
        _mock_structure(),
        preset="metal",
        dft_settings={
            "energy_unit": "Ry",
            "ecutwfc": 55.0,
            "ecutrho_mult": 10.0,
            "spin_polarized": True,
            "kmesh": [6, 6, 6],
        },
    )
    assert "ecutwfc = 55.00" in pw
    assert "ecutrho = 550.00" in pw
    assert "nspin = 2" in pw
    assert "6 6 6 0 0 0" in pw

    # Simulate SSSP present + pp_ae plot_num=17 failing, plot_num=21 succeeding
    monkeypatch.setenv("BADERKIT_HOME", str(tmp_path / "bkhome"))
    from baderkit.dft.installer import get_sssp_dir

    sdir = get_sssp_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "SSSP_1.3.0_PBE_efficiency.json").write_text("{}", encoding="utf-8")
    (sdir / "Si.UPF").write_text("<UPF/>", encoding="utf-8")

    calls = []

    def _fake_step(cmd, stdin_path, stdout_path, cwd, *args, **kwargs):
        calls.append(stdin_path.name)
        if stdin_path.name == "pp_ae.in":
            raise RuntimeError("plot_num=17 requires PAW")
        return "!    total energy              =     -10.0 Ry\n"

    with (
        patch("baderkit.dft.runners.qe._find_binary", return_value="/usr/bin/fake"),
        patch.object(runner, "_run_step", side_effect=_fake_step),
    ):
        res = runner.run(
            _mock_structure(),
            tmp_path / "qe_fb",
            dft_settings={"compute_elf": False},
        )
    assert "pp_ae.in" in calls and "pp_ae_21.in" in calls
    assert res.ae_charge_path.name == "charge_ae.cube"
    assert res.elf_path is None


def test_gaussian_default_parallel_mp_index_and_multicore_advanced(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    from baderkit.dft import DFT_PRESETS, resolve_dft_settings
    from baderkit.dft.mp_index import build_mp_index, get_index_status
    from baderkit.dft.runners.vasp import VaspRunner

    # 1. Default smearing is Gaussian on standard presets (mv kept for metal)
    for name in ("fast", "efficiency", "accurate", "insulator"):
        assert DFT_PRESETS[name].smearing_type == "gauss"
    assert DFT_PRESETS["metal"].smearing_type == "mv"

    # 2. Parallel build_mp_index fetches multiple pages cleanly
    db = tmp_path / "mp_par.sqlite"
    pages = {
        1: [
            {
                "material_id": f"mp-p1-{i}",
                "formula_pretty": "Si",
                "chemsys": "Si",
                "symmetry": {"symbol": "Fd-3m", "crystal_system": "Cubic"},
                "band_gap": 0.6,
                "energy_above_hull": 0.0,
                "nsites": 2,
                "volume": 40.0,
            }
            for i in range(5)
        ],
        2: [
            {
                "material_id": f"mp-p2-{i}",
                "formula_pretty": "NaCl",
                "chemsys": "Cl-Na",
                "symmetry": {"symbol": "Fm-3m", "crystal_system": "Cubic"},
                "band_gap": 5.0,
                "energy_above_hull": 0.0,
                "nsites": 2,
                "volume": 44.0,
            }
            for i in range(5)
        ],
        3: [
            {
                "material_id": f"mp-p3-{i}",
                "formula_pretty": "Ca2N",
                "chemsys": "Ca-N",
                "symmetry": {"symbol": "R-3m", "crystal_system": "Trigonal"},
                "band_gap": 0.0,
                "energy_above_hull": 0.0,
                "nsites": 3,
                "volume": 72.0,
            }
            for i in range(3)
        ],
    }

    def _fake_par(endpoint, params, api_key=None, **_kwargs):
        pg = params["_page"]
        return {
            "meta": {"total_doc": 13, "api_version": "0.88.5"},
            "data": pages.get(pg, []),
        }

    with patch("baderkit.dft.mp_index._mp_get", side_effect=_fake_par):
        built = build_mp_index(
            api_key="dummy", max_entries=0, page_size=5, workers=3, path=db
        )
    assert built["count"] == 13
    assert get_index_status(db)["count"] == 13

    # 3. Advanced settings resolve cleanly
    cfg = resolve_dft_settings(
        "efficiency",
        {
            "nprocs": 4,
            "omp_threads": 2,
            "mixing_beta": 0.45,
            "electron_maxstep": 250,
            "diagonalization": "cg",
            "xc": "RPBE",
            "maxiter": 500,
            "vasp_prec": "High",
            "vasp_algo": "Normal",
            "vasp_nelm": 150,
            "vasp_ncore": 4,
        },
    )
    assert cfg["smearing_type"] == "gauss"
    assert cfg["nprocs"] == 4 and cfg["omp_threads"] == 2
    assert cfg["mixing_beta"] == pytest.approx(0.45)
    assert cfg["electron_maxstep"] == 250 and cfg["diagonalization"] == "cg"
    assert cfg["xc"] == "RPBE" and cfg["maxiter"] == 500
    assert (
        cfg["vasp_prec"] == "High"
        and cfg["vasp_algo"] == "Normal"
        and cfg["vasp_nelm"] == 150
        and cfg["vasp_ncore"] == 4
    )

    # 4. QE uses mpirun -np N pw.x -i pw.in + OMP_NUM_THREADS and writes advanced fields
    runner = QuantumEspressoRunner()
    pw = runner.generate_pw_input(
        _mock_structure(),
        dft_settings={
            "mixing_beta": 0.45,
            "electron_maxstep": 250,
            "diagonalization": "cg",
        },
    )
    assert "smearing = 'gauss'" in pw
    assert "mixing_beta = 0.450" in pw
    assert "electron_maxstep = 250" in pw
    assert "diagonalization = 'cg'" in pw

    captured = {}

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env") or {}
        m = MagicMock()
        m.stdout = iter(["!    total energy              =     -10.0 Ry\n"])
        m.wait.return_value = 0
        return m

    with (
        patch(
            "baderkit.dft.runners.qe.find_mpi_launcher", return_value="/usr/bin/mpirun"
        ),
        patch("baderkit.dft.runners.qe._is_openmpi", return_value=False),
        patch("baderkit.dft.runners.qe.subprocess.Popen", side_effect=_fake_popen),
    ):
        (tmp_path / "pw.in").write_text(pw, encoding="utf-8")
        runner._run_step(
            ["/usr/bin/pw.x"],
            tmp_path / "pw.in",
            tmp_path / "pw.out",
            tmp_path,
            None,
            0.1,
            None,
            nprocs=4,
            omp_threads=2,
        )
    assert captured["cmd"] == [
        "/usr/bin/mpirun",
        "-np",
        "4",
        "/usr/bin/pw.x",
        "-i",
        "pw.in",
    ]
    assert captured["env"]["OMP_NUM_THREADS"] == "2"

    # 5. VASP writes PREC/ALGO/NELM/NCORE and ISMEAR=0 for default Gaussian smearing
    vwd = VaspRunner().write_inputs(
        _mock_structure(),
        tmp_path / "vasp_adv",
        dft_settings={
            "vasp_prec": "High",
            "vasp_algo": "Normal",
            "vasp_nelm": 150,
            "vasp_ncore": 4,
        },
    )
    incar = (vwd / "INCAR").read_text(encoding="utf-8")
    assert "ISMEAR = 0" in incar
    assert "PREC = High" in incar
    assert "ALGO = Normal" in incar
    assert "NELM = 150" in incar
    assert "NCORE = 4" in incar


def test_reconstruct_ae_false_across_runners(tmp_path):
    from baderkit.dft.runners.gpaw import GpawRunner
    from baderkit.dft.runners.qe import QuantumEspressoRunner
    from baderkit.dft.runners.vasp import VaspRunner

    struct = _mock_structure()
    cfg = {"reconstruct_ae": False}

    # QE skips pp_ae.in & plot_num = 17/21
    qwd = QuantumEspressoRunner().write_inputs(
        struct, tmp_path / "qe_no_ae", dft_settings=cfg
    )
    assert not (qwd / "pp_ae.in").exists()
    assert not (qwd / "pp_ae_valence.in").exists()
    slurm = (qwd / "submit.slurm").read_text(encoding="utf-8")
    assert "pp_ae.in" not in slurm

    # GPAW omits get_all_electron_density when reconstruct_ae=False
    gwd = GpawRunner().write_inputs(struct, tmp_path / "gpaw_no_ae", dft_settings=cfg)
    gscript = (gwd / "run_gpaw.py").read_text(encoding="utf-8")
    assert "get_all_electron_density" not in gscript
    assert "charge_pseudo.cube" in gscript

    # VASP sets LAECHG = .FALSE.
    vwd = VaspRunner().write_inputs(struct, tmp_path / "vasp_no_ae", dft_settings=cfg)
    incar = (vwd / "INCAR").read_text(encoding="utf-8")
    assert "LAECHG = .FALSE." in incar
