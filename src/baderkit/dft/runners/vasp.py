# -*- coding: utf-8 -*-
"""VASP runner generating POSCAR/INCAR/KPOINTS/POTCAR inputs and summing AECCAR0+AECCAR2."""

from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

from baderkit.dft.installer import (
    _find_binary,
    _get_configured_dft_paths,
    _is_openmpi,
    find_mpi_launcher,
)
from baderkit.dft.presets import kmesh_from_kspacing, resolve_dft_settings

from .base import DftJobResult, DftRunner

_VASP_ENERGY_RE = re.compile(r"energy\(sigma->0\)\s*=\s*([-\d.]+)")


def _unique_species_in_order(structure) -> list[str]:
    seen: list[str] = []
    for site in structure:
        sym = site.specie.symbol
        if sym not in seen:
            seen.append(sym)
    return seen


def _find_potcar_for_element(potcar_dir: Path, sym: str) -> Path | None:
    candidates = (
        potcar_dir / sym / "POTCAR",
        potcar_dir / f"{sym}_pv" / "POTCAR",
        potcar_dir / f"{sym}_sv" / "POTCAR",
        potcar_dir / f"POTCAR_{sym}",
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


class VaspRunner(DftRunner):
    name = "vasp"

    def write_inputs(
        self,
        structure,
        workdir: Path,
        preset: str = "efficiency",
        dft_settings: dict[str, Any] | None = None,
    ) -> Path:
        cfg = resolve_dft_settings(preset, dft_settings)
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)

        # POSCAR via pymatgen Structure.to(fmt="poscar")
        (wd / "POSCAR").write_text(structure.to(fmt="poscar"), encoding="utf-8")

        # INCAR
        ismear = (
            1
            if cfg["smearing_type"] in ("mv", "mp")
            else (-1 if cfg["smearing_type"] == "fd" else 0)
        )
        incar_lines = [
            f"SYSTEM = BaderKit {structure.composition.reduced_formula} ({cfg['preset']})",
            f"ENCUT = {float(cfg['ecutwfc_ev']):.1f}",
            f"PREC = {cfg['vasp_prec']}",
            f"ALGO = {cfg['vasp_algo']}",
            f"NELM = {int(cfg['vasp_nelm'])}",
            "IBRION = -1",
            "NSW = 0",
            "LCHARG = .TRUE.",
            f"LAECHG = {'.TRUE.' if cfg['reconstruct_ae'] else '.FALSE.'}",
            f"LELF = {'.TRUE.' if cfg['compute_elf'] else '.FALSE.'}",
            f"EDIFF = {cfg['conv_thr']:.1e}",
            f"ISMEAR = {ismear}",
            f"SIGMA = {max(0.01, float(cfg['smearing_ev'])):.4f}",
            f"ISPIN = {2 if cfg['spin_polarized'] else 1}",
            "ADDGRID = .TRUE.",
        ]
        if cfg["vasp_ncore"] is not None:
            incar_lines.append(f"NCORE = {int(cfg['vasp_ncore'])}")
        incar_lines.append("")
        (wd / "INCAR").write_text("\n".join(incar_lines), encoding="utf-8")

        # KPOINTS (Gamma-centered Monkhorst-Pack)
        kmesh = cfg["kmesh"] or kmesh_from_kspacing(structure, cfg["kspacing_inv_ang"])
        kpts_lines = [
            f"BaderKit k-mesh (kspacing={cfg['kspacing_inv_ang']:.3f} 1/A)",
            "0",
            "Gamma",
            f"{kmesh[0]} {kmesh[1]} {kmesh[2]}",
            "0 0 0",
            "",
        ]
        (wd / "KPOINTS").write_text("\n".join(kpts_lines), encoding="utf-8")

        # Auto-assemble POTCAR if vaspPotcarDir is configured
        potcar_root = _get_configured_dft_paths().get("vasp_potcar_dir", "")
        if potcar_root:
            proot = Path(potcar_root).expanduser()
            if proot.is_dir():
                chunks: list[bytes] = []
                all_found = True
                for sym in _unique_species_in_order(structure):
                    pfile = _find_potcar_for_element(proot, sym)
                    if pfile is None:
                        all_found = False
                        break
                    chunks.append(pfile.read_bytes())
                if all_found and chunks:
                    (wd / "POTCAR").write_bytes(b"".join(chunks))

        slurm = "\n".join(
            [
                "#!/bin/bash",
                "#SBATCH --job-name=baderkit_vasp",
                "#SBATCH --nodes=1",
                "#SBATCH --ntasks=16",
                "#SBATCH --time=04:00:00",
                "set -e",
                "mpirun vasp_std > vasp.out",
                "baderkit sum AECCAR0 AECCAR2 -o AECCAR_SUM",
                "baderkit bader CHGCAR -ref AECCAR_SUM -tot AECCAR_SUM",
                "",
            ]
        )
        (wd / "submit.slurm").write_text(slurm, encoding="utf-8")
        return wd

    def run(
        self,
        structure,
        workdir: Path,
        preset: str = "efficiency",
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        dft_settings: dict[str, Any] | None = None,
    ) -> DftJobResult:
        cfg = resolve_dft_settings(preset, dft_settings)
        paths_cfg = _get_configured_dft_paths()
        vasp_bin = None
        for vname in ("vasp_std", "vasp_gam", "vasp_ncl"):
            found = _find_binary(vname, "vasp", paths_cfg.get("vasp_path", ""), "")
            if found:
                vasp_bin = found
                break
        if not vasp_bin:
            raise RuntimeError(
                "VASP executable (vasp_std/vasp_gam/vasp_ncl) not found. "
                "Set your VASP path in the DFT warning banner or File → Settings."
            )

        wd = self.write_inputs(
            structure, workdir, preset=preset, dft_settings=dft_settings
        )
        if not (wd / "POTCAR").is_file():
            raise RuntimeError(
                "POTCAR not found in workdir and could not be assembled from vaspPotcarDir. "
                "Configure your VASP POTCAR folder in File → Settings."
            )

        nprocs = int(cfg["nprocs"])
        omp_t = int(cfg["omp_threads"])
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, omp_t))
        mpi_bin = find_mpi_launcher(vasp_bin) if nprocs > 1 else None
        if mpi_bin:
            extra_flags: list[str] = []
            if _is_openmpi(mpi_bin) and nprocs > max(1, (os.cpu_count() or 2) // 2):
                extra_flags.append("--oversubscribe")
            run_cmd = [mpi_bin, "-np", str(nprocs), *extra_flags, vasp_bin]
            mode_str = f"{nprocs} MPI ranks × {omp_t} OpenMP"
        else:
            run_cmd = [vasp_bin]
            mode_str = f"serial × {omp_t} OpenMP"

        if progress_cb:
            progress_cb(0.15, f"Running {Path(vasp_bin).name} ({mode_str})...")
        logs: list[str] = []
        with open(wd / "vasp.out", "w", encoding="utf-8") as fout:
            proc = subprocess.Popen(
                run_cmd,
                cwd=str(wd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    raise RuntimeError("VASP calculation cancelled.")
                fout.write(line)
                logs.append(line)
                m = _VASP_ENERGY_RE.search(line)
                if m and progress_cb:
                    progress_cb(0.65, f"VASP energy: {float(m.group(1)):.6f} eV")
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"VASP calculation failed (exit code {rc}).")

        chg_path = wd / "CHGCAR"
        ae0 = wd / "AECCAR0"
        ae2 = wd / "AECCAR2"
        ae_path = chg_path
        if cfg["reconstruct_ae"] and ae0.is_file() and ae2.is_file():
            if progress_cb:
                progress_cb(0.85, "Summing AECCAR0 + AECCAR2 into AECCAR_SUM...")
            from baderkit.toolkit.grid import Grid

            g0 = Grid.from_vasp(ae0)
            g2 = Grid.from_vasp(ae2)
            ae_sum = g0.linear_add(g2, scale_factor=1.0)
            ae_path = wd / "AECCAR_SUM"
            ae_sum.write(ae_path, output_format="vasp")

        full_log = "".join(logs)
        energies = [float(m) for m in _VASP_ENERGY_RE.findall(full_log)]
        elf_path = (
            (wd / "ELFCAR")
            if (cfg["compute_elf"] and (wd / "ELFCAR").is_file())
            else None
        )
        return DftJobResult(
            engine="vasp",
            workdir=wd,
            pseudo_charge_path=chg_path,
            ae_charge_path=ae_path,
            elf_path=elf_path,
            final_energy_ev=energies[-1] if energies else None,
            scf_energies=energies,
            stdout_log=full_log,
        )
