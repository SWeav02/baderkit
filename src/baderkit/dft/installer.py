# -*- coding: utf-8 -*-
"""Optional isolated runtime detector & auto-installer for QE (SSSP Efficiency) and GPAW."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen, urlretrieve

from .config import get_baderkit_home, get_mp_api_key_source, has_mp_api_key

SSSP_VERSION = "1.3.0"
SSSP_TAR_URL = (
    "https://archive.materialscloud.org/api/records/rcyfm-68h65/files/"
    "SSSP_1.3.0_PBE_efficiency.tar.gz/content"
)
SSSP_META_URL = (
    "https://archive.materialscloud.org/api/records/rcyfm-68h65/files/"
    "SSSP_1.3.0_PBE_efficiency.json/content"
)


def _micromamba_platform() -> str:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if sys_name == "linux":
        return "linux-aarch64" if "arm" in arch or "aarch64" in arch else "linux-64"
    if sys_name == "darwin":
        return "osx-arm64" if "arm" in arch else "osx-64"
    if sys_name == "windows":
        return "win-64"
    raise RuntimeError(f"Unsupported platform for micromamba: {sys_name} {arch}")


def get_envs_dir() -> Path:
    return get_baderkit_home() / "envs"


def get_sssp_dir() -> Path:
    return get_baderkit_home() / "pseudos" / f"sssp_{SSSP_VERSION}_efficiency"


def _get_configured_dft_paths() -> dict[str, str]:
    try:
        from baderkit.ui.server.settings import load_settings

        cfg = load_settings()
        return {
            "qe_path": str(cfg.get("qePath") or "").strip(),
            "gpaw_path": str(cfg.get("gpawPath") or "").strip(),
            "qe_install_dir": str(cfg.get("qeInstallDir") or "").strip(),
            "gpaw_install_dir": str(cfg.get("gpawInstallDir") or "").strip(),
            "vasp_path": str(cfg.get("vaspPath") or "").strip(),
            "vasp_potcar_dir": str(cfg.get("vaspPotcarDir") or "").strip(),
        }
    except Exception:
        return {
            "qe_path": "",
            "gpaw_path": "",
            "qe_install_dir": "",
            "gpaw_install_dir": "",
            "vasp_path": "",
            "vasp_potcar_dir": "",
        }


def _find_binary(
    name: str,
    env_name: str,
    custom_path: str | None = None,
    custom_install_dir: str | None = None,
) -> str | None:
    exe = f"{name}.exe" if os.name == "nt" else name
    cand_names = (exe, name) if exe != name else (exe,)
    env_bin_dir = "Library/bin" if os.name == "nt" else "bin"

    if custom_path is None or custom_install_dir is None:
        cfg = _get_configured_dft_paths()
        if custom_path is None:
            custom_path = cfg.get(f"{env_name}_path") or ""
        if custom_install_dir is None:
            custom_install_dir = cfg.get(f"{env_name}_install_dir") or ""

    if custom_path:
        cp = Path(custom_path).expanduser()
        if cp.is_file():
            if cp.name.lower() in (name.lower(), exe.lower()):
                return str(cp)
            for cname in cand_names:
                sibling = cp.parent / cname
                if sibling.is_file():
                    return str(sibling)
        elif cp.is_dir():
            for base in (cp, cp / "bin", cp / "Library/bin"):
                for cname in cand_names:
                    cand = base / cname
                    if cand.is_file():
                        return str(cand)

    if custom_install_dir:
        cid = Path(custom_install_dir).expanduser()
        for base in (
            cid / "bin",
            cid / "Library/bin",
            cid / env_name / "bin",
            cid / env_name / "Library/bin",
        ):
            for cname in cand_names:
                cand = base / cname
                if cand.is_file():
                    return str(cand)

    managed = get_envs_dir() / env_name / env_bin_dir / exe
    if managed.is_file():
        return str(managed)
    found = shutil.which(name)
    return found


def find_mpi_launcher(binary_path: str | Path | None = None) -> str | None:
    """Locate mpirun or mpiexec, preferring the sibling binary in the engine's env."""
    if binary_path:
        parent = Path(binary_path).expanduser().parent
        for name in ("mpirun", "mpiexec"):
            cand = parent / (f"{name}.exe" if os.name == "nt" else name)
            if cand.is_file():
                return str(cand)
    for name in ("mpirun", "mpiexec"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _is_openmpi(mpi_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [mpi_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = ((proc.stdout or "") + (proc.stderr or "")).lower()
        return "open mpi" in out or "openmpi" in out
    except Exception:
        return False


def _has_wsl2() -> bool:
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            ["wsl", "--status"], capture_output=True, text=True, timeout=5
        )
        return res.returncode == 0
    except Exception:
        return False


def get_engine_status() -> dict[str, Any]:
    """Inspect whether Quantum ESPRESSO, SSSP pseudos, GPAW, and MP key are available."""
    sys_name = platform.system().lower()
    cfg = _get_configured_dft_paths()
    pw = _find_binary("pw.x", "qe", cfg["qe_path"], cfg["qe_install_dir"])
    pp = _find_binary("pp.x", "qe", cfg["qe_path"], cfg["qe_install_dir"])
    sssp_dir = get_sssp_dir()
    sssp_meta = sssp_dir / "SSSP_1.3.0_PBE_efficiency.json"
    gpaw_bin = _find_binary("gpaw", "gpaw", cfg["gpaw_path"], cfg["gpaw_install_dir"])
    gpaw_py = _find_binary("python", "gpaw", cfg["gpaw_path"], cfg["gpaw_install_dir"])
    gpaw_installed = gpaw_bin is not None
    if not gpaw_installed:
        try:
            __import__("gpaw")
            gpaw_installed = True
        except ImportError:
            pass

    vasp_bin = None
    for vname in ("vasp_std", "vasp_gam", "vasp_ncl"):
        found = _find_binary(vname, "vasp", cfg["vasp_path"], "")
        if found:
            vasp_bin = found
            break
    potcar_dir = cfg["vasp_potcar_dir"]
    potcar_ok = bool(potcar_dir and Path(potcar_dir).expanduser().is_dir())
    cpus = os.cpu_count() or 1
    default_nprocs = max(1, min(max(1, cpus // 2), 8))
    mpi_bin = find_mpi_launcher(pw or gpaw_bin or vasp_bin)

    return {
        "platform": sys_name,
        "baderkit_home": str(get_baderkit_home()),
        "wsl2_available": _has_wsl2(),
        "compute": {
            "cpu_count": cpus,
            "default_nprocs": default_nprocs,
            "mpi_available": bool(mpi_bin),
            "mpi_launcher": mpi_bin,
        },
        "mp": {
            "configured": has_mp_api_key(),
            "source": get_mp_api_key_source(),
        },
        "qe": {
            "installed": bool(pw and pp),
            "pw_x": pw,
            "pp_x": pp,
            "configured_path": cfg["qe_path"],
            "install_dir": cfg["qe_install_dir"],
            "sssp_efficiency_installed": sssp_meta.is_file()
            and (any(sssp_dir.glob("*.UPF")) or any(sssp_dir.glob("*.upf"))),
            "sssp_dir": str(sssp_dir),
            "installable": True,
        },
        "gpaw": {
            "installed": gpaw_installed,
            "python": gpaw_py,
            "binary": gpaw_bin,
            "configured_path": cfg["gpaw_path"],
            "install_dir": cfg["gpaw_install_dir"],
            "installable": sys_name != "windows" or _has_wsl2(),
            "note": (
                "GPAW has no native Windows build; use WSL2 or Quantum ESPRESSO on Windows."
                if sys_name == "windows"
                else None
            ),
        },
        "vasp": {
            "installed": bool(vasp_bin),
            "binary": vasp_bin,
            "configured_path": cfg["vasp_path"],
            "potcar_dir": potcar_dir,
            "potcar_configured": potcar_ok,
            "installable": False,
        },
    }


def _ensure_micromamba(progress_cb: Callable[[float, str], None] | None = None) -> Path:
    bin_dir = get_baderkit_home() / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "micromamba.exe" if os.name == "nt" else "micromamba"
    mm_path = bin_dir / exe_name
    if mm_path.is_file():
        return mm_path

    plat = _micromamba_platform()
    url = f"https://micro.mamba.pm/api/micromamba/{plat}/latest"
    archive = bin_dir / "micromamba.tar.bz2"
    if progress_cb:
        progress_cb(0.1, f"Downloading micromamba ({plat})...")
    urlretrieve(url, archive)
    with tarfile.open(archive, "r:bz2") as tf:
        for member in tf.getmembers():
            if member.name.endswith(exe_name):
                data = tf.extractfile(member)
                if data is not None:
                    mm_path.write_bytes(data.read())
                    os.chmod(mm_path, 0o755)
                    break
    archive.unlink(missing_ok=True)
    if not mm_path.is_file():
        raise RuntimeError("Failed to extract micromamba binary from archive.")
    return mm_path


def _download_with_ua(url: str, dest: Path) -> None:
    req = Request(url, headers={"User-Agent": "baderkit/1.0"})
    with urlopen(req, timeout=120) as resp, open(dest, "wb") as fout:
        shutil.copyfileobj(resp, fout)


def download_sssp_efficiency(
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Download and extract the SSSP Efficiency (PBE) pseudopotential library."""
    target = get_sssp_dir()
    target.mkdir(parents=True, exist_ok=True)
    meta_path = target / f"SSSP_{SSSP_VERSION}_PBE_efficiency.json"
    if meta_path.is_file() and (any(target.glob("*.UPF")) or any(target.glob("*.upf"))):
        return target

    if progress_cb:
        progress_cb(0.7, "Downloading SSSP Efficiency PBE metadata...")
    _download_with_ua(SSSP_META_URL, meta_path)

    tar_path = target / "sssp.tar.gz"
    if progress_cb:
        progress_cb(0.75, "Downloading SSSP Efficiency PBE pseudopotentials...")
    _download_with_ua(SSSP_TAR_URL, tar_path)

    if progress_cb:
        progress_cb(0.9, "Extracting pseudopotentials...")
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name:
                continue
            src = tf.extractfile(member)
            if src is not None:
                (target / name).write_bytes(src.read())
    tar_path.unlink(missing_ok=True)
    return target


def load_sssp_metadata() -> dict[str, Any]:
    meta_path = get_sssp_dir() / f"SSSP_{SSSP_VERSION}_PBE_efficiency.json"
    if not meta_path.is_file():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def install_engine(
    engine: str = "qe",
    install_dir: str | Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Install Quantum ESPRESSO (+ SSSP Efficiency) or GPAW into ~/.baderkit/envs/ or `install_dir`."""
    eng = engine.strip().lower()
    if eng not in ("qe", "gpaw"):
        raise ValueError(f"Unsupported engine '{engine}'. Choose 'qe' or 'gpaw'.")
    if eng == "gpaw" and os.name == "nt":
        if not _has_wsl2():
            raise RuntimeError(
                "GPAW is not available natively on Windows and WSL2 was not detected. "
                "Install WSL2 or select Quantum ESPRESSO ('qe')."
            )
        raise RuntimeError(
            "On Windows, install GPAW inside your WSL2 distro with: "
            "conda create -n gpaw -c conda-forge gpaw ase gpaw-data"
        )

    mm = _ensure_micromamba(progress_cb=progress_cb)
    if install_dir:
        env_dir = Path(install_dir).expanduser().resolve()
    else:
        env_dir = get_envs_dir() / eng
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    pkgs = ["qe"] if eng == "qe" else ["gpaw", "ase", "gpaw-data"]

    if progress_cb:
        progress_cb(0.25, f"Creating isolated {eng} environment ({env_dir})...")
    cmd = [
        str(mm),
        "create",
        "-y",
        "-p",
        str(env_dir),
        "-c",
        "conda-forge",
        *pkgs,
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            raise RuntimeError(f"Installation of {eng} cancelled.")
        line_s = line.strip()
        if line_s and progress_cb:
            progress_cb(0.45, line_s[:160])
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"micromamba failed installing {eng} (exit code {rc}).")

    if eng == "qe":
        download_sssp_efficiency(progress_cb=progress_cb)

    try:
        from baderkit.ui.server.settings import save_settings

        updates: dict[str, Any] = {f"{eng}InstallDir": str(env_dir)}
        bin_name = "pw.x" if eng == "qe" else "gpaw"
        found = _find_binary(bin_name, eng, custom_install_dir=str(env_dir))
        if found:
            updates[f"{eng}Path"] = found
        save_settings(updates)
    except Exception:
        pass

    if progress_cb:
        progress_cb(1.0, f"{eng.upper()} installation complete.")
    return get_engine_status()
