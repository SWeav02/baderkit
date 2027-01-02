# -*- coding: utf-8 -*-
"""End-to-end MP/Structure -> QE/GPAW -> BaderKit automated analysis pipeline."""

from __future__ import annotations

import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from baderkit.toolkit.grid import Grid

from .mp_client import fetch_structure
from .presets import estimate_resources
from .runners import DftJobResult, GpawRunner, QuantumEspressoRunner, VaspRunner


@dataclass
class DftCalculationResult:
    engine: str
    preset: str
    formula: str
    dft_result: DftJobResult
    pseudo_charge_grid: Grid
    ae_charge_grid: Grid
    elf_grid: Grid | None = None


@dataclass
class AutomatedAnalysisResult:
    engine: str
    preset: str
    formula: str
    analysis_type: str
    dft_result: DftJobResult
    pseudo_charge_grid: Grid
    ae_charge_grid: Grid
    reference_grid: Grid
    analysis: Any


def _get_runner(engine: str):
    eng = engine.strip().lower()
    if eng == "qe":
        return QuantumEspressoRunner()
    if eng == "gpaw":
        return GpawRunner()
    if eng == "vasp":
        return VaspRunner()
    raise ValueError(
        f"Unsupported DFT engine '{engine}'. Choose 'qe', 'gpaw', or 'vasp'."
    )


def export_hpc_bundle(
    structure,
    out_dir: str | Path,
    engine: str = "qe",
    preset: str = "efficiency",
    dft_settings: dict[str, Any] | None = None,
) -> Path:
    """Write ready-to-submit QE, GPAW, or VASP input files and SLURM script without running."""
    runner = _get_runner(engine)
    return runner.write_inputs(
        structure, Path(out_dir), preset=preset, dft_settings=dft_settings
    )


def run_dft_calculation(
    structure=None,
    material_id: str | None = None,
    api_key: str | None = None,
    engine: str = "qe",
    preset: str = "efficiency",
    workdir: str | Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    dft_settings: dict[str, Any] | None = None,
) -> DftCalculationResult:
    """
    Run an automated QE, GPAW, or VASP calculation (defaulting to SSSP Efficiency + AE density)
    and return the resulting pseudo, all-electron, and optional ELF grids without running
    a BaderKit analysis automatically.
    """
    if structure is None:
        if not material_id:
            raise ValueError("Provide either `structure` or `material_id`.")
        if progress_cb:
            progress_cb(0.02, f"Fetching {material_id} from Materials Project...")
        structure = fetch_structure(material_id, api_key=api_key)

    res_est = estimate_resources(
        structure, preset=preset, engine=engine, dft_settings=dft_settings
    )
    if progress_cb and res_est["warning"]:
        progress_cb(0.05, res_est["warning"])

    runner = _get_runner(engine)
    wd = (
        Path(workdir)
        if workdir
        else Path(tempfile.mkdtemp(prefix=f"baderkit_{engine}_"))
    )
    dft_res = runner.run(
        structure=structure,
        workdir=wd,
        preset=preset,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        dft_settings=dft_settings,
    )

    if progress_cb:
        progress_cb(0.94, "Loading pseudo, all-electron, and ELF grids...")
    pseudo_grid = Grid.from_dynamic(dft_res.pseudo_charge_path)
    ae_grid = (
        pseudo_grid
        if dft_res.ae_charge_path == dft_res.pseudo_charge_path
        else Grid.from_dynamic(dft_res.ae_charge_path)
    )
    elf_grid = (
        Grid.from_dynamic(dft_res.elf_path)
        if dft_res.elf_path and dft_res.elf_path.exists()
        else None
    )
    if progress_cb:
        progress_cb(1.0, "DFT charge density calculation complete.")

    return DftCalculationResult(
        engine=engine,
        preset=preset,
        formula=structure.composition.reduced_formula,
        dft_result=dft_res,
        pseudo_charge_grid=pseudo_grid,
        ae_charge_grid=ae_grid,
        elf_grid=elf_grid,
    )


def run_automated_analysis(
    structure=None,
    material_id: str | None = None,
    api_key: str | None = None,
    engine: str = "qe",
    preset: str = "efficiency",
    analysis_type: str = "bader",
    workdir: str | Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    dft_settings: dict[str, Any] | None = None,
    **analysis_kwargs,
) -> AutomatedAnalysisResult:
    """
    Run an automated QE, GPAW, or VASP calculation (defaulting to SSSP Efficiency + AE density)
    followed by a BaderKit analysis.

    Per Henkelman's recommendation, reported charges are always integrated from the
    smooth pseudo valence density (`charge_grid=pseudo_charge_grid`), while basin
    boundaries use the all-electron density (`reference_grid=ae_charge_grid`) for
    Bader or ELF (`reference_grid=elf_grid`) for BadELF/ELF analyses.
    """
    dft_calc = run_dft_calculation(
        structure=structure,
        material_id=material_id,
        api_key=api_key,
        engine=engine,
        preset=preset,
        workdir=workdir,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        dft_settings=dft_settings,
    )
    pseudo_grid = dft_calc.pseudo_charge_grid
    ae_grid = dft_calc.ae_charge_grid
    elf_grid = dft_calc.elf_grid
    dft_res = dft_calc.dft_result

    atype = analysis_type.strip().lower()
    if progress_cb:
        progress_cb(
            0.95,
            f"Running {atype} (charges=pseudo, basins={'AE' if atype == 'bader' else 'ELF'})...",
        )

    if atype == "bader":
        from baderkit.bader import Bader

        ref_grid = ae_grid
        analysis = Bader(
            charge_grid=pseudo_grid,
            total_charge_grid=ae_grid,
            reference_grid=ae_grid,
            **analysis_kwargs,
        )
    elif atype == "badelf":
        from baderkit.elf_analysis import Badelf

        ref_grid = elf_grid if elf_grid is not None else ae_grid
        analysis = Badelf(
            charge_grid=pseudo_grid,
            total_charge_grid=ae_grid,
            reference_grid=ref_grid,
            **analysis_kwargs,
        )
    elif atype == "elf_labeler":
        from baderkit.elf_analysis import ElfLabeler

        ref_grid = elf_grid if elf_grid is not None else ae_grid
        analysis = ElfLabeler(
            charge_grid=pseudo_grid,
            total_charge_grid=ae_grid,
            reference_grid=ref_grid,
            **analysis_kwargs,
        )
    elif atype == "elf_radii":
        from baderkit.elf_analysis import ElfRadii

        ref_grid = elf_grid if elf_grid is not None else ae_grid
        analysis = ElfRadii(
            charge_grid=pseudo_grid,
            total_charge_grid=ae_grid,
            reference_grid=ref_grid,
            **analysis_kwargs,
        )
    elif atype == "overlap":
        from baderkit.elf_analysis import BasinOverlap

        ref_grid = elf_grid if elf_grid is not None else ae_grid
        analysis = BasinOverlap(
            charge_grid=pseudo_grid,
            total_charge_grid=ae_grid,
            reference_grid=ref_grid,
            **analysis_kwargs,
        )
    else:
        raise ValueError(f"Unsupported automated analysis type '{analysis_type}'.")

    if progress_cb:
        progress_cb(1.0, "Automated DFT + analysis complete.")

    return AutomatedAnalysisResult(
        engine=engine,
        preset=preset,
        formula=dft_calc.formula,
        analysis_type=atype,
        dft_result=dft_res,
        pseudo_charge_grid=pseudo_grid,
        ae_charge_grid=ae_grid,
        reference_grid=ref_grid,
        analysis=analysis,
    )
