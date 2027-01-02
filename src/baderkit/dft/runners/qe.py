# -*- coding: utf-8 -*-
"""Quantum ESPRESSO runner generating SSSP Efficiency inputs + pseudo/AE/ELF grids."""

from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

from baderkit.dft.installer import (
    _find_binary,
    _is_openmpi,
    download_sssp_efficiency,
    find_mpi_launcher,
    get_sssp_dir,
    load_sssp_metadata,
)
from baderkit.dft.presets import (
    RY_TO_EV,
    kmesh_from_kspacing,
    resolve_dft_settings,
)

from .base import DftJobResult, DftRunner

_SCF_ENERGY_RE = re.compile(r"total energy\s+=\s+([-\d.]+)\s+Ry")


def parse_qe_scf_energies(text: str) -> list[float]:
    """Extract per-iteration SCF total energies (converted from Ry to eV)."""
    return [float(m) * RY_TO_EV for m in _SCF_ENERGY_RE.findall(text)]


def _extract_qe_error(cwd: Path, stdout_path: Path) -> str:
    """Extract the actionable error message from CRASH or the %%%%% block in stdout."""
    for candidate in (cwd / "CRASH", stdout_path):
        if not candidate.is_file():
            continue
        try:
            txt = candidate.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        blocks = re.findall(r"%+\s*\n(.*?)\n\s*%+", txt, flags=re.S)
        if blocks:
            cleaned = " ".join(
                line.strip() for line in blocks[-1].splitlines() if line.strip()
            )
            if cleaned:
                return cleaned
    return ""


class QuantumEspressoRunner(DftRunner):
    name = "qe"

    def generate_pw_input(
        self,
        structure,
        preset: str = "efficiency",
        pseudo_dir: str | Path | None = None,
        prefix: str = "baderkit",
        outdir: str = "./tmp",
        dft_settings: dict[str, Any] | None = None,
    ) -> str:
        cfg = resolve_dft_settings(preset, dft_settings)
        meta = load_sssp_metadata()
        species = sorted({site.specie.symbol for site in structure})

        ecutwfc = float(cfg["ecutwfc_ry"])
        ecutrho = float(cfg["ecutrho_ry"])
        pseudo_lines = []
        for sym in species:
            entry = meta.get(sym, {})
            fname = entry.get("filename", f"{sym}.UPF")
            if not cfg["explicit_ecut"]:
                if "cutoff_wfc" in entry:
                    ecutwfc = max(ecutwfc, float(entry["cutoff_wfc"]))
                if "cutoff_rho" in entry:
                    ecutrho = max(ecutrho, float(entry["cutoff_rho"]))
            else:
                ecutrho = max(ecutrho, ecutwfc * float(cfg["ecutrho_mult"]))
            mass = 0.0
            for site in structure:
                if site.specie.symbol == sym:
                    mass = float(site.specie.atomic_mass)
                    break
            pseudo_lines.append(f"  {sym:<3s} {mass:8.4f}  {fname}")

        kmesh = cfg["kmesh"] or kmesh_from_kspacing(structure, cfg["kspacing_inv_ang"])
        pdir = str(pseudo_dir or cfg["pseudo_dir"] or get_sssp_dir())
        lat = structure.lattice.matrix
        cell_lines = [
            f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}" for row in lat
        ]
        pos_lines = [
            f"  {site.specie.symbol:<3s} {site.frac_coords[0]:14.9f} "
            f"{site.frac_coords[1]:14.9f} {site.frac_coords[2]:14.9f}"
            for site in structure
        ]

        sys_lines = [
            "&SYSTEM",
            "  ibrav = 0,",
            f"  nat = {len(structure)},",
            f"  ntyp = {len(species)},",
            f"  ecutwfc = {ecutwfc:.2f},",
            f"  ecutrho = {ecutrho:.2f},",
            "  occupations = 'smearing',",
            f"  smearing = '{cfg['smearing_type']}',",
            f"  degauss = {cfg['smearing_ry']},",
        ]
        if cfg["spin_polarized"]:
            sys_lines.append("  nspin = 2,")
        sys_lines.append("/")

        return "\n".join(
            [
                "&CONTROL",
                "  calculation = 'scf',",
                f"  prefix = '{prefix}',",
                f"  outdir = '{outdir}',",
                f"  pseudo_dir = '{pdir}',",
                "  verbosity = 'low',",
                "/",
                *sys_lines,
                "&ELECTRONS",
                f"  electron_maxstep = {int(cfg['electron_maxstep'])},",
                f"  conv_thr = {cfg['conv_thr']:.1e},",
                f"  mixing_beta = {float(cfg['mixing_beta']):.3f},",
                f"  diagonalization = '{cfg['diagonalization']}',",
                "/",
                "ATOMIC_SPECIES",
                *pseudo_lines,
                "CELL_PARAMETERS angstrom",
                *cell_lines,
                "ATOMIC_POSITIONS crystal",
                *pos_lines,
                "K_POINTS automatic",
                f"  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0",
                "",
            ]
        )

    @staticmethod
    def generate_pp_input(
        plot_num: int,
        fileout: str,
        prefix: str = "baderkit",
        outdir: str = "./tmp",
    ) -> str:
        """
        Generate pp.x input:
          - plot_num = 0  : smooth pseudo valence charge density (for Henkelman charges)
          - plot_num = 17 : all-electron PAW reconstructed charge density (for basins)
          - plot_num = 21 : all-electron density incl. core (fallback for USPP/PAW)
          - plot_num = 8  : Electron Localization Function (ELF)
        """
        return "\n".join(
            [
                "&INPUTPP",
                f"  prefix = '{prefix}',",
                f"  outdir = '{outdir}',",
                f"  filplot = 'pp_{plot_num}.dat',",
                f"  plot_num = {plot_num},",
                "/",
                "&PLOT",
                "  iflag = 3,",
                "  output_format = 6,",  # Gaussian cube format
                f"  fileout = '{fileout}',",
                "/",
                "",
            ]
        )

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
        (wd / "pw.in").write_text(
            self.generate_pw_input(structure, preset=preset, dft_settings=dft_settings),
            encoding="utf-8",
        )
        (wd / "pp_pseudo.in").write_text(
            self.generate_pp_input(0, "charge_pseudo.cube"), encoding="utf-8"
        )
        slurm_lines = [
            "#!/bin/bash",
            "#SBATCH --job-name=baderkit_qe",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=16",
            "#SBATCH --time=04:00:00",
            "set -e",
            "mpirun pw.x < pw.in > pw.out",
            "mpirun pp.x < pp_pseudo.in > pp_pseudo.out",
        ]
        if cfg["reconstruct_ae"]:
            (wd / "pp_ae.in").write_text(
                self.generate_pp_input(17, "charge_ae.cube"), encoding="utf-8"
            )
            slurm_lines.append("mpirun pp.x < pp_ae.in > pp_ae.out")
        if cfg["compute_elf"]:
            (wd / "pp_elf.in").write_text(
                self.generate_pp_input(8, "elf.cube"), encoding="utf-8"
            )
            slurm_lines.append("mpirun pp.x < pp_elf.in > pp_elf.out")
        if cfg["reconstruct_ae"]:
            slurm_lines.append(
                "baderkit bader charge_pseudo.cube -ref charge_ae.cube -tot charge_ae.cube"
            )
        else:
            slurm_lines.append("baderkit bader charge_pseudo.cube")
        slurm_lines.append("")
        (wd / "submit.slurm").write_text("\n".join(slurm_lines), encoding="utf-8")
        return wd

    def _run_step(
        self,
        cmd: list[str],
        stdin_path: Path,
        stdout_path: Path,
        cwd: Path,
        progress_cb,
        base_progress: float,
        cancel_event: threading.Event | None,
        nprocs: int = 1,
        omp_threads: int = 1,
    ) -> str:
        logs = []
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, int(omp_threads)))
        mpi_bin = find_mpi_launcher(cmd[0]) if nprocs > 1 else None
        if mpi_bin:
            extra_flags: list[str] = []
            if _is_openmpi(mpi_bin) and nprocs > max(1, (os.cpu_count() or 2) // 2):
                extra_flags.append("--oversubscribe")
            full_cmd = [
                mpi_bin,
                "-np",
                str(int(nprocs)),
                *extra_flags,
                cmd[0],
                "-i",
                stdin_path.name,
            ]
            use_stdin = False
        else:
            full_cmd = list(cmd)
            use_stdin = True

        with (
            open(stdin_path, "r", encoding="utf-8") as fin,
            open(stdout_path, "w", encoding="utf-8") as fout,
        ):
            proc = subprocess.Popen(
                full_cmd,
                stdin=fin if use_stdin else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=str(cwd),
                env=env,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    raise RuntimeError("QE calculation cancelled.")
                fout.write(line)
                logs.append(line)
                m = _SCF_ENERGY_RE.search(line)
                if m and progress_cb:
                    e_ev = float(m.group(1)) * RY_TO_EV
                    progress_cb(
                        min(0.65, base_progress + 0.02),
                        f"SCF energy: {e_ev:.6f} eV",
                    )
            rc = proc.wait()
        if rc != 0:
            detail = _extract_qe_error(cwd, stdout_path)
            msg = f"{cmd[0]} failed on {stdin_path.name} (exit code {rc})."
            if detail:
                msg = f"{msg} Detail: {detail}"
            raise RuntimeError(msg)
        return "".join(logs)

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
        pw_bin = _find_binary("pw.x", "qe")
        pp_bin = _find_binary("pp.x", "qe")
        if not pw_bin or not pp_bin:
            raise RuntimeError(
                "Quantum ESPRESSO (pw.x/pp.x) is not installed. Run auto-install first."
            )

        sssp_dir = (
            Path(cfg["pseudo_dir"]).expanduser()
            if cfg["pseudo_dir"]
            else get_sssp_dir()
        )
        if not cfg["pseudo_dir"]:
            meta_file = sssp_dir / "SSSP_1.3.0_PBE_efficiency.json"
            if not meta_file.is_file() or not (
                any(sssp_dir.glob("*.UPF")) or any(sssp_dir.glob("*.upf"))
            ):
                if progress_cb:
                    progress_cb(
                        0.05,
                        "SSSP Efficiency pseudopotentials missing — downloading automatically...",
                    )
                download_sssp_efficiency(progress_cb=progress_cb)

        wd = self.write_inputs(
            structure, workdir, preset=preset, dft_settings=dft_settings
        )
        nprocs = int(cfg["nprocs"])
        omp_t = int(cfg["omp_threads"])
        if progress_cb:
            mpi_found = bool(find_mpi_launcher(pw_bin)) if nprocs > 1 else False
            mode_str = (
                f"{nprocs} MPI ranks × {omp_t} OpenMP"
                if mpi_found
                else f"serial × {omp_t} OpenMP"
            )
            progress_cb(0.1, f"Running pw.x SCF calculation ({mode_str})...")
        pw_log = self._run_step(
            [pw_bin],
            wd / "pw.in",
            wd / "pw.out",
            wd,
            progress_cb,
            0.1,
            cancel_event,
            nprocs=nprocs,
            omp_threads=omp_t,
        )
        if progress_cb:
            progress_cb(
                0.68, "Extracting smooth pseudo valence density (plot_num=0)..."
            )
        self._run_step(
            [pp_bin],
            wd / "pp_pseudo.in",
            wd / "pp_pseudo.out",
            wd,
            progress_cb,
            0.68,
            cancel_event,
            nprocs=1,
            omp_threads=omp_t,
        )

        # Try plot_num=17 (PAW AE), then plot_num=21 (total density incl. core), else pseudo
        ae_path = wd / "charge_pseudo.cube"
        if cfg["reconstruct_ae"]:
            ae_path = wd / "charge_ae.cube"
            if progress_cb:
                progress_cb(
                    0.78, "Reconstructing PAW all-electron density (plot_num=17)..."
                )
            try:
                self._run_step(
                    [pp_bin],
                    wd / "pp_ae.in",
                    wd / "pp_ae.out",
                    wd,
                    progress_cb,
                    0.78,
                    cancel_event,
                )
            except Exception:
                if progress_cb:
                    progress_cb(
                        0.80,
                        "plot_num=17 unavailable for this pseudopotential; retrying with plot_num=21...",
                    )
                (wd / "pp_ae_21.in").write_text(
                    self.generate_pp_input(21, "charge_ae.cube"), encoding="utf-8"
                )
                try:
                    self._run_step(
                        [pp_bin],
                        wd / "pp_ae_21.in",
                        wd / "pp_ae_21.out",
                        wd,
                        progress_cb,
                        0.80,
                        cancel_event,
                    )
                except Exception:
                    if progress_cb:
                        progress_cb(
                            0.84,
                            "All-electron reconstruction unavailable; falling back to smooth pseudo density.",
                        )
                    ae_path = wd / "charge_pseudo.cube"

        elf_path: Path | None = None
        if cfg["compute_elf"]:
            if progress_cb:
                progress_cb(
                    0.88, "Extracting Electron Localization Function (plot_num=8)..."
                )
            try:
                self._run_step(
                    [pp_bin],
                    wd / "pp_elf.in",
                    wd / "pp_elf.out",
                    wd,
                    progress_cb,
                    0.88,
                    cancel_event,
                )
                elf_path = wd / "elf.cube"
            except Exception:
                if progress_cb:
                    progress_cb(
                        0.91,
                        "ELF post-processing unavailable for this pseudopotential; continuing without ELF.",
                    )
                elf_path = None

        energies = parse_qe_scf_energies(pw_log)
        return DftJobResult(
            engine="qe",
            workdir=wd,
            pseudo_charge_path=wd / "charge_pseudo.cube",
            ae_charge_path=ae_path,
            elf_path=elf_path,
            final_energy_ev=energies[-1] if energies else None,
            scf_energies=energies,
            stdout_log=pw_log,
        )
