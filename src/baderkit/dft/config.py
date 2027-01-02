# -*- coding: utf-8 -*-
"""Local configuration directory and API key storage for optional DFT features."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def get_baderkit_home() -> Path:
    """Return ~/.baderkit (overridable via BADERKIT_HOME)."""
    override = os.environ.get("BADERKIT_HOME")
    base = Path(override) if override else Path.home() / ".baderkit"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_config_path() -> Path:
    return get_baderkit_home() / "config.json"


def load_config() -> dict[str, Any]:
    path = get_config_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config(data: dict[str, Any]) -> Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass
    return path


def _use_keyring() -> bool:
    """Only touch the real OS keyring when not isolated via BADERKIT_HOME."""
    return not bool(os.environ.get("BADERKIT_HOME"))


def get_mp_api_key(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit.strip()
    env_key = os.environ.get("MP_API_KEY") or os.environ.get("PMG_MAPI_KEY")
    if env_key:
        return env_key.strip()
    if _use_keyring():
        try:
            import keyring

            kr = keyring.get_password("baderkit", "mp_api_key")
            if kr:
                return kr.strip()
        except Exception:
            pass
    cfg = load_config()
    key = cfg.get("mp_api_key")
    return str(key).strip() if key else None


def save_mp_api_key(api_key: str) -> str:
    """Save the Materials Project API key in OS keyring (if installed) or 0600 config."""
    key = api_key.strip()
    if _use_keyring():
        try:
            import keyring

            keyring.set_password("baderkit", "mp_api_key", key)
            return "keyring"
        except Exception:
            pass
    cfg = load_config()
    cfg["mp_api_key"] = key
    save_config(cfg)
    return str(get_config_path())


def get_mp_api_key_source() -> str:
    """Return where the active MP API key comes from: 'env', 'saved', or 'none'."""
    if os.environ.get("MP_API_KEY") or os.environ.get("PMG_MAPI_KEY"):
        return "env"
    if _use_keyring():
        try:
            import keyring

            if keyring.get_password("baderkit", "mp_api_key"):
                return "saved"
        except Exception:
            pass
    cfg = load_config()
    if cfg.get("mp_api_key"):
        return "saved"
    return "none"


def has_mp_api_key() -> bool:
    """Return True if a Materials Project API key is available from any source."""
    return get_mp_api_key_source() != "none"


def delete_mp_api_key() -> bool:
    """Delete any saved Materials Project API key from keyring and config.json."""
    removed = False
    if _use_keyring():
        try:
            import keyring

            if keyring.get_password("baderkit", "mp_api_key"):
                keyring.delete_password("baderkit", "mp_api_key")
                removed = True
        except Exception:
            pass
    cfg = load_config()
    if "mp_api_key" in cfg:
        cfg.pop("mp_api_key", None)
        save_config(cfg)
        removed = True
    return removed
