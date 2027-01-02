# -*- coding: utf-8 -*-
"""DFT calculation presets (with unit conversion & custom overrides) and resource estimator."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

RY_TO_EV = 13.605693122994
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903


@dataclass(frozen=True)
class DftPreset:
    name: str
    description: str
    kspacing: float  # 1/Angstrom
    ecutwfc_ry: float  # fallback QE cutoff in Ry if SSSP metadata missing
    ecutrho_mult: float  # ecutrho = ecutwfc * mult (8-12x recommended for PAW/AE)
    gpaw_ecut_ev: float
    gpaw_grid_refinement: int
    conv_thr: float
    smearing_degauss: float  # Ry (QE)
    fft_scale: float  # extra grid density multiplier for accurate Bader/ELF
    smearing_type: str = "gauss"  # gauss | mv | fd | mp


def detect_compute_resources() -> dict[str, Any]:
    """Detect available CPU cores and a sensible default MPI rank count."""
    cpus = os.cpu_count() or 1
    default_nprocs = max(1, min(max(1, cpus // 2), 8))
    return {"cpu_count": cpus, "default_nprocs": default_nprocs}


DFT_PRESETS: dict[str, DftPreset] = {
    "fast": DftPreset(
        name="fast",
        description="Quick exploratory run (coarse k-mesh, standard PAW grid).",
        kspacing=0.40,
        ecutwfc_ry=45.0,
        ecutrho_mult=8.0,
        gpaw_ecut_ev=400.0,
        gpaw_grid_refinement=2,
        conv_thr=1.0e-6,
        smearing_degauss=0.02,
        fft_scale=1.5,
        smearing_type="gauss",
    ),
    "efficiency": DftPreset(
        name="efficiency",
        description="Default balanced preset: SSSP Efficiency PBE cutoffs + AE core density.",
        kspacing=0.25,
        ecutwfc_ry=60.0,
        ecutrho_mult=8.0,
        gpaw_ecut_ev=520.0,
        gpaw_grid_refinement=4,
        conv_thr=1.0e-7,
        smearing_degauss=0.01,
        fft_scale=2.0,
        smearing_type="gauss",
    ),
    "accurate": DftPreset(
        name="accurate",
        description="High-precision preset: dense k-mesh, tight SCF, fine AE/ELF FFT grid.",
        kspacing=0.16,
        ecutwfc_ry=80.0,
        ecutrho_mult=10.0,
        gpaw_ecut_ev=700.0,
        gpaw_grid_refinement=4,
        conv_thr=1.0e-8,
        smearing_degauss=0.005,
        fft_scale=2.5,
        smearing_type="gauss",
    ),
    "metal": DftPreset(
        name="metal",
        description="Metallic systems: dense k-mesh with Marzari-Vanderbilt cold smearing.",
        kspacing=0.18,
        ecutwfc_ry=65.0,
        ecutrho_mult=8.0,
        gpaw_ecut_ev=560.0,
        gpaw_grid_refinement=4,
        conv_thr=1.0e-8,
        smearing_degauss=0.015,
        fft_scale=2.0,
        smearing_type="mv",
    ),
    "insulator": DftPreset(
        name="insulator",
        description="Semiconductors & insulators: lighter k-mesh with tight Gaussian smearing.",
        kspacing=0.30,
        ecutwfc_ry=60.0,
        ecutrho_mult=8.0,
        gpaw_ecut_ev=520.0,
        gpaw_grid_refinement=4,
        conv_thr=1.0e-8,
        smearing_degauss=0.002,
        fft_scale=2.0,
        smearing_type="gauss",
    ),
}


def get_preset(name: str = "efficiency") -> DftPreset:
    key = (name or "efficiency").strip().lower()
    if key == "custom":
        return DFT_PRESETS["efficiency"]
    if key not in DFT_PRESETS:
        raise ValueError(
            f"Unknown DFT preset '{name}'. Choose from {sorted(DFT_PRESETS)}."
        )
    return DFT_PRESETS[key]


def convert_energy(value: float, from_unit: str, to_unit: str) -> float:
    """Convert energy between 'eV', 'Ry', and 'Ha'."""
    fu = (from_unit or "eV").strip().lower()
    tu = (to_unit or "eV").strip().lower()
    val = float(value)
    if fu == tu:
        return val
    if fu == "ev":
        ev = val
    elif fu == "ry":
        ev = val * RY_TO_EV
    elif fu == "ha":
        ev = val * HA_TO_EV
    else:
        raise ValueError(f"Unsupported energy unit '{from_unit}'")

    if tu == "ev":
        return ev
    if tu == "ry":
        return ev / RY_TO_EV
    if tu == "ha":
        return ev / HA_TO_EV
    raise ValueError(f"Unsupported energy unit '{to_unit}'")


def convert_kspacing(value: float, from_unit: str, to_unit: str) -> float:
    """Convert reciprocal k-spacing between '1/A' (1/Angstrom) and '1/Bohr'."""
    fu = (from_unit or "1/A").strip().lower().replace("å", "a")
    tu = (to_unit or "1/A").strip().lower().replace("å", "a")
    val = float(value)
    if fu == tu:
        return val
    if fu in ("1/a", "a-1", "ang-1", "1/ang"):
        inv_ang = val
    elif fu in ("1/bohr", "bohr-1"):
        inv_ang = val / BOHR_TO_ANG
    else:
        raise ValueError(f"Unsupported k-spacing unit '{from_unit}'")

    if tu in ("1/a", "a-1", "ang-1", "1/ang"):
        return inv_ang
    if tu in ("1/bohr", "bohr-1"):
        return inv_ang * BOHR_TO_ANG
    raise ValueError(f"Unsupported k-spacing unit '{to_unit}'")


def resolve_dft_settings(
    preset: str = "efficiency",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Resolve preset + user overrides (with energy_unit & kspacing_unit conversion)
    into canonical settings consumed by QE, GPAW, and VASP runners.
    """
    p = get_preset(preset)
    ov = overrides or {}
    e_unit = str(ov.get("energy_unit") or "eV").strip()
    k_unit = str(ov.get("kspacing_unit") or "1/A").strip()

    if ov.get("ecutwfc") is not None and str(ov.get("ecutwfc")).strip() != "":
        ecutwfc_ry = convert_energy(float(ov["ecutwfc"]), e_unit, "Ry")
        ecutwfc_ev = convert_energy(float(ov["ecutwfc"]), e_unit, "eV")
    else:
        ecutwfc_ry = float(p.ecutwfc_ry)
        ecutwfc_ev = float(p.gpaw_ecut_ev)

    ecutrho_mult = (
        float(ov["ecutrho_mult"])
        if ov.get("ecutrho_mult") is not None
        and str(ov.get("ecutrho_mult")).strip() != ""
        else float(p.ecutrho_mult)
    )
    ecutrho_ry = ecutwfc_ry * max(4.0, ecutrho_mult)

    if ov.get("kspacing") is not None and str(ov.get("kspacing")).strip() != "":
        kspacing_inv_ang = max(
            0.02, convert_kspacing(float(ov["kspacing"]), k_unit, "1/A")
        )
    else:
        kspacing_inv_ang = float(p.kspacing)

    kmesh_override: tuple[int, int, int] | None = None
    raw_kmesh = ov.get("kmesh")
    if isinstance(raw_kmesh, (list, tuple)) and len(raw_kmesh) == 3:
        vals = [int(x) for x in raw_kmesh if x is not None and str(x).strip() != ""]
        if len(vals) == 3 and all(v >= 1 for v in vals):
            kmesh_override = (vals[0], vals[1], vals[2])

    smearing_type = str(ov.get("smearing_type") or p.smearing_type).strip().lower()
    if smearing_type not in ("mv", "gauss", "fd", "mp"):
        smearing_type = p.smearing_type

    if (
        ov.get("smearing_width") is not None
        and str(ov.get("smearing_width")).strip() != ""
    ):
        smearing_ry = max(
            0.0, convert_energy(float(ov["smearing_width"]), e_unit, "Ry")
        )
    else:
        smearing_ry = float(p.smearing_degauss)
    smearing_ev = smearing_ry * RY_TO_EV

    if ov.get("conv_thr") is not None and str(ov.get("conv_thr")).strip() != "":
        conv_thr = max(1e-12, float(ov["conv_thr"]))
    else:
        conv_thr = float(p.conv_thr)

    grid_refinement = (
        max(1, min(8, int(ov["grid_refinement"])))
        if ov.get("grid_refinement") is not None
        and str(ov.get("grid_refinement")).strip() != ""
        else int(p.gpaw_grid_refinement)
    )

    comp = detect_compute_resources()
    raw_np = ov.get("nprocs")
    if raw_np is None or str(raw_np).strip().lower() in ("", "auto", "0"):
        nprocs = int(comp["default_nprocs"])
    else:
        nprocs = max(1, int(raw_np))

    raw_omp = ov.get("omp_threads")
    if raw_omp is None or str(raw_omp).strip().lower() in ("", "auto", "0"):
        omp_threads = 1 if nprocs > 1 else max(1, min(comp["cpu_count"] // 2, 4))
    else:
        omp_threads = max(1, int(raw_omp))

    mixing_beta = (
        max(0.05, min(0.95, float(ov["mixing_beta"])))
        if ov.get("mixing_beta") is not None
        and str(ov.get("mixing_beta")).strip() != ""
        else 0.7
    )
    electron_maxstep = (
        max(10, int(ov["electron_maxstep"]))
        if ov.get("electron_maxstep") is not None
        and str(ov.get("electron_maxstep")).strip() != ""
        else 100
    )
    diagonalization = str(ov.get("diagonalization") or "david").strip().lower()
    if diagonalization not in ("david", "cg"):
        diagonalization = "david"
    pseudo_dir = str(ov.get("pseudo_dir") or "").strip() or None

    xc = str(ov.get("xc") or "PBE").strip().upper()
    if xc not in ("PBE", "RPBE", "LDA"):
        xc = "PBE"
    maxiter = (
        max(20, int(ov["maxiter"]))
        if ov.get("maxiter") is not None and str(ov.get("maxiter")).strip() != ""
        else 333
    )

    vasp_prec = str(ov.get("vasp_prec") or "Accurate").strip().capitalize()
    if vasp_prec not in ("Accurate", "Normal", "High"):
        vasp_prec = "Accurate"
    vasp_algo = str(ov.get("vasp_algo") or "Fast").strip().capitalize()
    if vasp_algo not in ("Fast", "Normal", "All"):
        vasp_algo = "Fast"
    vasp_nelm = (
        max(10, int(ov["vasp_nelm"]))
        if ov.get("vasp_nelm") is not None and str(ov.get("vasp_nelm")).strip() != ""
        else 100
    )
    raw_ncore = ov.get("vasp_ncore")
    vasp_ncore = (
        max(1, int(raw_ncore))
        if raw_ncore is not None and str(raw_ncore).strip() not in ("", "0")
        else None
    )

    return {
        "preset": p.name,
        "ecutwfc_ry": ecutwfc_ry,
        "ecutwfc_ev": ecutwfc_ev,
        "ecutrho_mult": ecutrho_mult,
        "ecutrho_ry": ecutrho_ry,
        "explicit_ecut": ov.get("ecutwfc") is not None
        and str(ov.get("ecutwfc")).strip() != "",
        "kspacing_inv_ang": kspacing_inv_ang,
        "kmesh": kmesh_override,
        "smearing_type": smearing_type,
        "smearing_ry": smearing_ry,
        "smearing_ev": smearing_ev,
        "conv_thr": conv_thr,
        "spin_polarized": bool(ov.get("spin_polarized", False)),
        "compute_elf": bool(ov.get("compute_elf", True)),
        "reconstruct_ae": bool(ov.get("reconstruct_ae", True)),
        "grid_refinement": grid_refinement,
        "fft_scale": float(p.fft_scale),
        "energy_unit": e_unit,
        "kspacing_unit": k_unit,
        "nprocs": nprocs,
        "omp_threads": omp_threads,
        "mixing_beta": mixing_beta,
        "electron_maxstep": electron_maxstep,
        "diagonalization": diagonalization,
        "pseudo_dir": pseudo_dir,
        "xc": xc,
        "maxiter": maxiter,
        "vasp_prec": vasp_prec,
        "vasp_algo": vasp_algo,
        "vasp_nelm": vasp_nelm,
        "vasp_ncore": vasp_ncore,
    }


def list_presets_payload() -> list[dict[str, Any]]:
    """Serialize all built-in DFT presets with both Ry and eV values for the UI."""
    out = []
    for name in ("efficiency", "fast", "accurate", "metal", "insulator"):
        p = DFT_PRESETS[name]
        out.append(
            {
                "name": p.name,
                "description": p.description,
                "kspacing": p.kspacing,
                "ecutwfc_ry": p.ecutwfc_ry,
                "ecutwfc_ev": round(p.gpaw_ecut_ev, 1),
                "ecutrho_mult": p.ecutrho_mult,
                "grid_refinement": p.gpaw_grid_refinement,
                "conv_thr": p.conv_thr,
                "smearing_type": p.smearing_type,
                "smearing_ry": p.smearing_degauss,
                "smearing_ev": round(p.smearing_degauss * RY_TO_EV, 5),
                "fft_scale": p.fft_scale,
            }
        )
    return out


def kmesh_from_kspacing(structure, kspacing: float) -> tuple[int, int, int]:
    """Compute a Monkhorst-Pack k-point grid matching target kspacing (1/Å)."""
    recip = structure.lattice.reciprocal_lattice
    lengths = recip.abc
    return (
        max(1, int(math.ceil(lengths[0] / kspacing))),
        max(1, int(math.ceil(lengths[1] / kspacing))),
        max(1, int(math.ceil(lengths[2] / kspacing))),
    )


def estimate_resources(
    structure,
    preset: str = "efficiency",
    engine: str = "qe",
    dft_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate memory, FFT grid, and whether local execution is recommended."""
    cfg = resolve_dft_settings(preset, dft_settings)
    n_sites = len(structure)
    vol = float(structure.volume)
    kmesh = cfg["kmesh"] or kmesh_from_kspacing(structure, cfg["kspacing_inv_ang"])
    n_kpts = kmesh[0] * kmesh[1] * kmesh[2]
    est_ram_mb = round(
        max(256.0, vol * (cfg["fft_scale"] ** 2) * 0.45 + n_sites * 60.0), 1
    )
    est_minutes = round(max(0.2, (n_sites**2.2) * (n_kpts**0.5) * 0.005), 1)
    n_cpus = os.cpu_count() or 1
    recommend_hpc = n_sites > 24 or est_ram_mb > 6000.0
    return {
        "engine": engine,
        "preset": cfg["preset"],
        "n_sites": n_sites,
        "volume_a3": round(vol, 2),
        "kmesh": list(kmesh),
        "estimated_ram_mb": est_ram_mb,
        "estimated_minutes": est_minutes,
        "cpu_cores": n_cpus,
        "recommend_hpc": recommend_hpc,
        "warning": (
            "Large cell detected; consider exporting an HPC/SLURM input bundle."
            if recommend_hpc
            else None
        ),
    }
