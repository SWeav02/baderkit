# -*- coding: utf-8 -*-
"""Cross-platform user settings persistence modeled on PeriLens."""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_SETTINGS: dict[str, Any] = {
    "themeMode": "Dark",  # Backward-compatible active theme name
    "colorScheme": "dark",  # "light" | "dark"
    "lightTheme": "Light",  # Customizable theme used in Light mode
    "darkTheme": "Dark",  # Customizable theme used in Dark mode
    "sidebarSide": "left",  # "left" | "right"
    "sidebarCollapsed": False,
    "fontFamily": "system",  # "system" | "sans" | "serif" | "mono"
    "fontScale": "normal",  # "compact" | "normal" | "large" | "xlarge"
    "numPrecision": "auto",  # "auto" | "2" | "3" | "4"
    "highContrast": False,
    "reducedMotion": False,
    "suppressElfRefWarning": False,
    "customThemes": {},
    "customColormaps": {},
    "shortcuts": {
        "openGrid": "Ctrl+O",
        "saveProject": "Ctrl+S",
        "openSettings": "Ctrl+,",
        "toggleSidebar": "Ctrl+B",
        "toggleConsole": "Ctrl+`",
        "exportImage": "Ctrl+Shift+E",
        "resetCamera": "R",
    },
    "maxRamMb": 1536,
    "sidebarWidth": 350,
    "consoleHeight": 240,
    "qePath": "",
    "gpawPath": "",
    "vaspPath": "",
    "vaspPotcarDir": "",
    "qeInstallDir": "",
    "gpawInstallDir": "",
    "dftEnergyUnit": "eV",
    "dftKspacingUnit": "1/A",
    "defaultDftPreset": "efficiency",
    "customDftPresets": {},
    "defaultOutputDir": "",
    "lastBrowseDir": "",
    "recentFiles": [],
}


def get_default_output_dir(settings: dict[str, Any] | None = None) -> Path:
    """Return the configured default calculation output directory."""
    cfg = settings if isinstance(settings, dict) else load_settings()
    raw = str(cfg.get("defaultOutputDir") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / "BaderKit_Calculations"


def get_settings_path() -> Path:
    """Return the OS-appropriate config file path for BaderKit Studio."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "BaderKit" / "settings.json"
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "BaderKit"
            / "settings.json"
        )
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "baderkit" / "settings.json"


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load persisted settings merged over defaults."""
    cfg = copy.deepcopy(DEFAULT_SETTINGS)
    cfg["lastBrowseDir"] = str(Path.cwd())
    target = path or get_settings_path()
    try:
        if target.is_file():
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if k in DEFAULT_SETTINGS:
                        if k == "shortcuts" and isinstance(v, dict):
                            merged = copy.deepcopy(DEFAULT_SETTINGS["shortcuts"])
                            merged.update(
                                {sk: str(sv) for sk, sv in v.items() if sk in merged}
                            )
                            cfg["shortcuts"] = merged
                        else:
                            cfg[k] = v
    except Exception:
        pass
    return cfg


def save_settings(updates: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Merge updates into persisted settings and write atomically."""
    target = path or get_settings_path()
    cfg = load_settings(target)
    if isinstance(updates, dict):
        for k, v in updates.items():
            if k in DEFAULT_SETTINGS:
                if k == "shortcuts" and isinstance(v, dict):
                    merged = copy.deepcopy(DEFAULT_SETTINGS["shortcuts"])
                    if isinstance(cfg.get("shortcuts"), dict):
                        merged.update(
                            {
                                sk: str(sv)
                                for sk, sv in cfg["shortcuts"].items()
                                if sk in merged
                            }
                        )
                    merged.update({sk: str(sv) for sk, sv in v.items() if sk in merged})
                    cfg["shortcuts"] = merged
                else:
                    cfg[k] = v
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        pass
    return cfg


def reset_settings(path: Path | None = None) -> dict[str, Any]:
    """Reset settings back to defaults."""
    target = path or get_settings_path()
    cfg = copy.deepcopy(DEFAULT_SETTINGS)
    cfg["lastBrowseDir"] = str(Path.cwd())
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        pass
    return cfg
