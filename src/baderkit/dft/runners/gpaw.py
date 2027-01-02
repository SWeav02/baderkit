# -*- coding: utf-8 -*-
"""GPAW runner generating ASE/GPAW scripts outputting pseudo charge, AE charge, and ELF."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

from baderkit.dft.installer import _find_binary, _is_openmpi, find_mpi_launcher
from baderkit.dft.presets import kmesh_from_kspacing, resolve_dft_settings

from .base import DftJobResult, DftRunner


class GpawRunner(DftRunner):
    name = "gpaw"

    def generate_script(
        self,
        structure,
        preset: str = "efficiency",
        dft_settings: dict[str, Any] | None = None,
    ) -> str:
        cfg = resolve_dft_settings(preset, dft_settings)
        kmesh = cfg["kmesh"] or kmesh_from_kspacing(structure, cfg["kspacing_inv_ang"])
        cell = [list(map(float, row)) for row in structure.lattice.matrix]
        symbols = [site.specie.symbol for site in structure]
        fracs = [list(map(float, site.frac_coords)) for site in structure]
        spin_line = "    spinpol=True,\n" if cfg["spin_polarized"] else ""
        smear_ev = round(float(cfg["smearing_ev"]), 6)
        st = cfg["smearing_type"]
        if st == "mv":
            occ_expr = f'{{"name": "marzari-vanderbilt", "width": {smear_ev}}}'
        elif st == "mp":
            occ_expr = f'{{"name": "methfessel-paxton", "width": {smear_ev}}}'
        else:
            occ_expr = f"FermiDirac({smear_ev})"

        ae_block = ""
        if cfg["reconstruct_ae"]:
            ae_block = f"""
# 2. All-electron PAW density (used as reference_grid for accurate basin boundaries)
rho_ae = calc.get_all_electron_density(gridrefinement={cfg["grid_refinement"]})
write("charge_ae.cube", atoms, data=rho_ae)
"""
        elf_block = ""
        if cfg["compute_elf"]:
            elf_block = f"""
# 3. Electron Localization Function (ELF)
elf_calc = ELF(calc)
elf_calc.update()
elf_grid = elf_calc.get_electronic_localization_function(gridrefinement={cfg["grid_refinement"]})
write("elf.cube", atoms, data=elf_grid)
"""

        return f"""# -*- coding: utf-8 -*-
\"\"\"Auto-generated GPAW script for BaderKit ({cfg["preset"]} preset).\"\"\"
import numpy as np
from ase import Atoms
from ase.io import write
from gpaw import GPAW, PW, FermiDirac
from gpaw.elf import ELF

atoms = Atoms(
    symbols={symbols!r},
    scaled_positions={fracs!r},
    cell={cell!r},
    pbc=True,
)
calc = GPAW(
    mode=PW({round(float(cfg["ecutwfc_ev"]), 2)}),
    xc="{cfg["xc"]}",
    kpts={kmesh!r},
{spin_line}    occupations={occ_expr},
    maxiter={int(cfg["maxiter"])},
    convergence={{"energy": {cfg["conv_thr"]}}},
    txt="gpaw.txt",
)
atoms.calc = calc
energy = atoms.get_potential_energy()
print(f"FINAL_ENERGY_EV={{energy:.8f}}", flush=True)

# 1. Smooth pseudo valence density (used for Henkelman-recommended reported charges)
rho_pseudo = calc.get_pseudo_density(gridrefinement={cfg["grid_refinement"]})
write("charge_pseudo.cube", atoms, data=rho_pseudo)
{ae_block}{elf_block}"""

    def write_inputs(
        self,
        structure,
        workdir: Path,
        preset: str = "efficiency",
        dft_settings: dict[str, Any] | None = None,
    ) -> Path:
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "run_gpaw.py").write_text(
            self.generate_script(structure, preset=preset, dft_settings=dft_settings),
            encoding="utf-8",
        )
        slurm = "\n".join(
            [
                "#!/bin/bash",
                "#SBATCH --job-name=baderkit_gpaw",
                "#SBATCH --nodes=1",
                "#SBATCH --ntasks=16",
                "#SBATCH --time=04:00:00",
                "set -e",
                "gpaw python run_gpaw.py",
                "baderkit bader charge_pseudo.cube -ref charge_ae.cube -tot charge_ae.cube",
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
        py_bin = _find_binary("python", "gpaw")
        if not py_bin:
            raise RuntimeError("GPAW is not installed. Run auto-install first.")
        wd = self.write_inputs(
            structure, workdir, preset=preset, dft_settings=dft_settings
        )
        nprocs = int(cfg["nprocs"])
        omp_t = int(cfg["omp_threads"])
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, omp_t))
        mpi_bin = find_mpi_launcher(py_bin) if nprocs > 1 else None
        if mpi_bin:
            extra_flags: list[str] = []
            if _is_openmpi(mpi_bin) and nprocs > max(1, (os.cpu_count() or 2) // 2):
                extra_flags.append("--oversubscribe")
            run_cmd = [mpi_bin, "-np", str(nprocs), *extra_flags, py_bin, "run_gpaw.py"]
            mode_str = f"{nprocs} MPI ranks × {omp_t} OpenMP"
        else:
            run_cmd = [py_bin, "run_gpaw.py"]
            mode_str = f"serial × {omp_t} OpenMP"
        if progress_cb:
            progress_cb(0.15, f"Running GPAW SCF calculation ({mode_str})...")
        proc = subprocess.Popen(
            run_cmd,
            cwd=str(wd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        logs = []
        final_e = None
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("GPAW calculation cancelled.")
            logs.append(line)
            if "FINAL_ENERGY_EV=" in line:
                final_e = float(line.split("=", 1)[1].strip())
                if progress_cb:
                    progress_cb(0.9, f"GPAW converged: {final_e:.6f} eV")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"GPAW calculation failed (exit code {rc}).")
        elf_path = wd / "elf.cube" if cfg["compute_elf"] else None
        ae_path = (
            wd / "charge_ae.cube"
            if cfg["reconstruct_ae"]
            else wd / "charge_pseudo.cube"
        )
        return DftJobResult(
            engine="gpaw",
            workdir=wd,
            pseudo_charge_path=wd / "charge_pseudo.cube",
            ae_charge_path=ae_path,
            elf_path=elf_path,
            final_energy_ev=final_e,
            scf_energies=[final_e] if final_e is not None else [],
            stdout_log="".join(logs),
        )
