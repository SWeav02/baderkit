# -*- coding: utf-8 -*-
"""Localhost HTTP + SSE + binary mesh sidecar server using only Python stdlib."""

from __future__ import annotations

import base64
import csv
import hmac
import io
import json
import mimetypes
import queue
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from baderkit.plotting.scene import (
    MeshBuffer,
    build_atoms_and_bonds,
    build_critical_points,
    build_isosurface,
    build_manifold_surface,
    build_slice_plane,
    build_voronoi_planes,
    export_glb,
    export_obj,
    export_stl,
    export_webgl_html,
    fit_plane_to_points,
)
from baderkit.toolkit.grid import Grid

from .jobs import EventBus, JobManager
from .session import (
    WorkspaceManager,
    _json_safe,
    detect_pseudopotentials_in_dir,
    extract_analysis_payload,
    format_analysis_console,
    load_workspace_bkit,
    save_workspace_bkit,
)
from .settings import (
    get_default_output_dir,
    load_settings,
    reset_settings,
    save_settings,
)

_BUILTIN_STATIC_DIR = Path(__file__).parent / "static"
_ANALYSIS_LOCK = threading.Lock()


def _find_static_dir() -> Path:
    # Prefer compiled Tauri/React desktop/dist when running from a source checkout
    repo_dist = Path(__file__).resolve().parents[4] / "desktop" / "dist"
    if (repo_dist / "index.html").exists():
        return repo_dist
    return _BUILTIN_STATIC_DIR


class BaderKitServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        token: str | None = None,
        max_ram_mb: float | None = None,
        static_dir: Path | None = None,
    ):
        self.auth_token = token or secrets.token_urlsafe(24)
        self.settings = load_settings()
        budget = (
            float(max_ram_mb)
            if max_ram_mb is not None
            else float(self.settings.get("maxRamMb", 1536.0))
        )
        self.events = EventBus()
        self.jobs = JobManager(self.events, on_job_failed=self._on_job_failed)
        self.workspace = WorkspaceManager(max_ram_mb=budget)
        self.static_dir = static_dir or _find_static_dir()
        super().__init__(server_address, _BaderKitHandler)

    def _on_job_failed(self, job) -> None:
        self.log_console(
            "error",
            f"Job failed: {job.kind}",
            job.error or "Unknown error",
            tab_id=job.tab_id,
        )

    def log_console(
        self,
        kind: str,
        title: str,
        text: str,
        tab_id: str | None = None,
        meta: dict[str, Any] | None = None,
        tables: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = self.workspace.append_console(
            kind=kind,
            title=title,
            text=text,
            tab_id=tab_id,
            meta=meta,
            tables=tables,
            payload=payload,
        )
        self.events.publish("console", entry)
        return entry

    def public_settings(self) -> dict[str, Any]:
        from baderkit.dft.config import get_mp_api_key_source, has_mp_api_key

        out = dict(self.settings)
        out["mpApiKeyConfigured"] = has_mp_api_key()
        out["mpApiKeySource"] = get_mp_api_key_source()
        out["resolvedDefaultOutputDir"] = str(get_default_output_dir(self.settings))
        return out

    def server_close(self) -> None:
        self.jobs.shutdown()
        self.workspace.close()
        super().server_close()


def _run_analysis_on_tab(
    tab, workspace: WorkspaceManager, body: dict[str, Any], report
):
    with _ANALYSIS_LOCK:
        return _run_analysis_on_tab_locked(tab, workspace, body, report)


def _run_analysis_on_tab_locked(
    tab, workspace: WorkspaceManager, body: dict[str, Any], report
):
    analysis_type = str(body.get("analysis_type", "bader")).lower()
    params = dict(body.get("params") or {})
    report(0.1, f"Loading grids for {analysis_type}...")

    charge_grid = workspace.get_grid(tab, "charge_grid")
    total_grid = (
        workspace.get_grid(tab, "total_charge_grid")
        if "total_charge_grid" in tab.grid_keys
        else None
    )
    ref_grid = (
        workspace.get_grid(tab, "reference_grid")
        if "reference_grid" in tab.grid_keys
        else None
    )

    # Auto-detect pseudopotentials in the calculation directory for oxidation states
    if (
        analysis_type in ("bader", "badelf", "elf_labeler", "elf_radii", "overlap")
        and "valence_counts" not in params
        and tab.calc_dir
    ):
        _, vc = detect_pseudopotentials_in_dir(tab.calc_dir)
        if vc:
            params["valence_counts"] = vc

    report(0.3, f"Running {analysis_type} analysis...")
    if analysis_type == "bader":
        from baderkit.bader import Bader

        obj = Bader(
            charge_grid=charge_grid,
            total_charge_grid=total_grid,
            reference_grid=ref_grid,
            **params,
        )
    elif analysis_type == "badelf":
        from baderkit.elf_analysis import Badelf

        obj = Badelf(
            charge_grid=charge_grid,
            total_charge_grid=total_grid,
            reference_grid=ref_grid,
            **params,
        )
    elif analysis_type == "elf_labeler":
        from baderkit.elf_analysis import ElfLabeler

        obj = ElfLabeler(
            charge_grid=charge_grid,
            total_charge_grid=total_grid,
            reference_grid=ref_grid,
            **params,
        )
    elif analysis_type == "elf_radii":
        from baderkit.elf_analysis import ElfRadii

        obj = ElfRadii(
            charge_grid=charge_grid,
            total_charge_grid=total_grid,
            reference_grid=ref_grid,
            **params,
        )
    elif analysis_type == "overlap":
        from baderkit.elf_analysis import BasinOverlap

        obj = BasinOverlap(
            charge_grid=charge_grid,
            total_charge_grid=total_grid,
            reference_grid=ref_grid,
            **params,
        )
    elif analysis_type == "critical_points":
        from baderkit.critical_points.critical_points import CriticalPoints

        obj = CriticalPoints(
            charge_grid=charge_grid,
            total_charge_grid=total_grid,
            reference_grid=ref_grid,
            **params,
        )
    else:
        raise ValueError(f"Unsupported analysis type: {analysis_type}")

    report(0.75, "Extracting summaries and tables...")
    summary, tables = extract_analysis_payload(obj, analysis_type)
    tab.analysis = obj
    tab.analysis_type = analysis_type
    tab.analysis_params = params
    tab.kind = analysis_type
    tab.summary = summary
    tab.tables = tables
    tab.invalidate_overlay_caches()
    workspace.governor.enforce(workspace, active_tab_id=tab.id)
    report(1.0, f"{analysis_type} complete")
    return {"tab_id": tab.id, "analysis_type": analysis_type}


def _resolve_label_arrays(analysis):
    """Return (atom_labels, basin_labels, feature_labels) across analysis types."""
    atom_lbls = getattr(analysis, "atom_labels", None)

    labeler = getattr(analysis, "labeler", None)
    feature_lbls = getattr(analysis, "type_basin_labels", None)
    if feature_lbls is None and labeler is not None:
        feature_lbls = getattr(labeler, "type_basin_labels", None)

    basin_lbls = getattr(analysis, "maxima_basin_labels", None)
    if basin_lbls is None:
        for attr in ("bader", "elf_bader"):
            sub = getattr(analysis, attr, None)
            if sub is not None:
                basin_lbls = getattr(sub, "maxima_basin_labels", None)
                if basin_lbls is not None:
                    break
    if basin_lbls is None and labeler is not None:
        sub = getattr(labeler, "elf_bader", None)
        if sub is not None:
            basin_lbls = getattr(sub, "maxima_basin_labels", None)

    return atom_lbls, basin_lbls, feature_lbls


def _compute_basin_mask(tab, grid: Grid) -> np.ndarray | None:
    analysis = tab.analysis
    if analysis is None:
        return None
    scene = tab.scene
    mode = str(scene.basin_mode or "all").lower()
    if mode == "all":
        return None
    atom_lbls, basin_lbls, feature_lbls = _resolve_label_arrays(analysis)
    gshape = tuple(int(x) for x in grid.shape)

    def _mask_for(arr, idxs):
        if arr is None or tuple(int(x) for x in arr.shape) != gshape:
            return None
        if not idxs:
            return np.zeros(gshape, dtype=np.bool_)
        return np.isin(arr, idxs)

    if mode == "atom":
        return _mask_for(atom_lbls, scene.visible_atoms_basins)
    if mode == "basin":
        return _mask_for(basin_lbls, scene.visible_basins)
    if mode == "feature":
        return _mask_for(feature_lbls, scene.visible_features)

    # Legacy "selected" mode fallback
    if scene.visible_features and feature_lbls is not None:
        return _mask_for(feature_lbls, scene.visible_features)
    if scene.visible_atoms_basins and atom_lbls is not None:
        return _mask_for(atom_lbls, scene.visible_atoms_basins)
    if scene.visible_basins and basin_lbls is not None:
        return _mask_for(basin_lbls, scene.visible_basins)
    return None


_CONSOLE_ERROR_PREFIXES = (
    "/api/dft/",
    "/api/grid/",
    "/api/workspace/",
    "/api/tabs/open",
    "/api/export/",
)


def _should_log_api_error(path: str) -> bool:
    return any(path.startswith(p) for p in _CONSOLE_ERROR_PREFIXES)


def _pick_native_dialog(
    mode: str = "dir",
    initial_dir: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Open a native OS file/folder dialog, returning {native, cancelled, path}."""
    m = "file" if str(mode).lower() == "file" else "dir"
    dlg_title = title or (
        "Select File — BaderKit Studio"
        if m == "file"
        else "Select Folder — BaderKit Studio"
    )
    start = Path(initial_dir).expanduser() if initial_dir else Path.home()
    if start.is_file():
        start = start.parent
    if not start.exists():
        start = Path.home()
    start_str = str(start.resolve())

    def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    # 1. Linux zenity
    if sys.platform.startswith("linux") and shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--title={dlg_title}"]
        if m == "dir":
            cmd.append("--directory")
        cmd.append(f"--filename={start_str}/")
        try:
            proc = _run_cmd(cmd)
            if proc.returncode == 0:
                chosen = proc.stdout.strip()
                return {
                    "native": True,
                    "cancelled": not bool(chosen),
                    "path": chosen or None,
                }
            if proc.returncode == 1:
                return {"native": True, "cancelled": True, "path": None}
        except Exception:
            pass

    # 2. Linux kdialog
    if sys.platform.startswith("linux") and shutil.which("kdialog"):
        cmd = (
            ["kdialog", "--getexistingdirectory", start_str, "--title", dlg_title]
            if m == "dir"
            else ["kdialog", "--getopenfilename", start_str, "--title", dlg_title]
        )
        try:
            proc = _run_cmd(cmd)
            if proc.returncode == 0:
                chosen = proc.stdout.strip()
                return {
                    "native": True,
                    "cancelled": not bool(chosen),
                    "path": chosen or None,
                }
            if proc.returncode == 1:
                return {"native": True, "cancelled": True, "path": None}
        except Exception:
            pass

    # 3. macOS osascript
    if sys.platform == "darwin" and shutil.which("osascript"):
        if m == "dir":
            script = (
                f'POSIX path of (choose folder with prompt "{dlg_title}" '
                f'default location (POSIX file "{start_str}"))'
            )
        else:
            script = (
                f'POSIX path of (choose file with prompt "{dlg_title}" '
                f'default location (POSIX file "{start_str}"))'
            )
        try:
            proc = _run_cmd(["osascript", "-e", script])
            if proc.returncode == 0:
                chosen = proc.stdout.strip()
                return {
                    "native": True,
                    "cancelled": not bool(chosen),
                    "path": chosen or None,
                }
            if "User canceled" in (proc.stderr or "") or proc.returncode == 1:
                return {"native": True, "cancelled": True, "path": None}
        except Exception:
            pass

    # 4. Cross-platform tkinter subprocess fallback
    tk_script = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        f"mode = {m!r}\n"
        f"init = {start_str!r}\n"
        f"title = {dlg_title!r}\n"
        "if mode == 'dir':\n"
        "    res = filedialog.askdirectory(initialdir=init, title=title)\n"
        "else:\n"
        "    res = filedialog.askopenfilename(initialdir=init, title=title)\n"
        "root.destroy()\n"
        "if res:\n"
        "    print(res)\n"
    )
    try:
        proc = _run_cmd([sys.executable, "-c", tk_script])
        if proc.returncode == 0:
            chosen = proc.stdout.strip()
            return {
                "native": True,
                "cancelled": not bool(chosen),
                "path": chosen or None,
            }
    except Exception:
        pass

    return {"native": False, "cancelled": False, "path": None}


class _BaderKitHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # Keep stdout clean when run as a desktop sidecar
        pass

    def _server(self) -> BaderKitServer:
        return self.server  # type: ignore[return-value]

    def _check_auth(self, query: dict[str, list[str]]) -> bool:
        expected = self._server().auth_token
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return hmac.compare_digest(auth[7:].strip(), expected)
        raw_cookie = self.headers.get("Cookie", "")
        if raw_cookie:
            cookie = SimpleCookie()
            try:
                cookie.load(raw_cookie)
                morsel = cookie.get("baderkit_session")
                if morsel and morsel.value:
                    return hmac.compare_digest(morsel.value, expected)
            except Exception:
                pass
        return False

    def _allowed_origin(self) -> str | None:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return None
        if origin in ("tauri://localhost", "http://tauri.localhost"):
            return origin
        port = self._server().server_address[1]
        if origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            return origin
        return None

    def _is_local_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if not host:
            return True
        hostname = (
            host.rsplit(":", 1)[0]
            if not host.startswith("[")
            else host.split("]", 1)[0] + "]"
        )
        return hostname in ("127.0.0.1", "localhost", "[::1]")

    def _send_bytes(
        self,
        data: bytes,
        status: int = 200,
        content_type: str = "application/octet-stream",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        allowed = self._allowed_origin()
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS"
        )
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(_json_safe(obj)).encode("utf-8")
        self._send_bytes(body, status=status, content_type="application/json")

    def _send_error_json(self, msg: str, status: int = 400) -> None:
        self._send_json({"error": msg}, status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self._send_bytes(b"", status=204, content_type="text/plain")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "app": "baderkit-server",
                    "memory": self._server().workspace.memory_status(),
                }
            )
            return

        if path.startswith("/api/"):
            if not self._check_auth(query):
                self._send_error_json("Unauthorized", status=401)
                return
            self._handle_api_get(path, query)
            return

        if path == "/favicon.ico":
            self._serve_static("/logo_icon.svg")
            return

        # Serve static frontend files
        self._serve_static(path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if not self._check_auth(query):
            self._send_error_json("Unauthorized", status=401)
            return
        try:
            body = self._read_json()
            self._handle_api_post(parsed.path, body)
        except KeyError as exc:
            msg = str(exc)
            if _should_log_api_error(parsed.path):
                self._server().log_console(
                    "error", f"Request failed: {parsed.path}", msg
                )
            self._send_error_json(msg, status=404)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if _should_log_api_error(parsed.path):
                self._server().log_console(
                    "error", f"Request failed: {parsed.path}", msg
                )
            self._send_error_json(msg, status=400)

    def do_PATCH(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        srv = self._server()
        query = parse_qs(parsed.query)
        if not self._check_auth(query):
            self._send_error_json("Unauthorized", status=401)
            return
        try:
            body = self._read_json()
            parts = [p for p in parsed.path.split("/") if p]
            # PATCH /api/tabs/{id}/scene
            if len(parts) == 4 and parts[:2] == ["api", "tabs"] and parts[3] == "scene":
                tab = self._server().workspace.get_tab(parts[2], hydrate=False)
                tab.scene.update(body)
                self._send_json(tab.scene.to_dict())
                return
            if parsed.path == "/api/settings":
                updated = save_settings(body)
                self._server().settings = updated
                if "maxRamMb" in body:
                    self._server().workspace.governor.max_ram_mb = max(
                        64.0, float(updated["maxRamMb"])
                    )
                self._send_json(self._server().public_settings())
                return
            self._send_error_json("Not found", status=404)
        except KeyError as exc:
            msg = str(exc)
            if _should_log_api_error(path):
                srv.log_console("error", f"Request failed: {path}", msg)
            self._send_error_json(msg, status=404)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if _should_log_api_error(path):
                srv.log_console("error", f"Request failed: {path}", msg)
            self._send_error_json(msg, status=400)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if not self._check_auth(query):
            self._send_error_json("Unauthorized", status=401)
            return
        parts = [p for p in parsed.path.split("/") if p]
        if parsed.path == "/api/settings/mp-key":
            from baderkit.dft.config import (
                delete_mp_api_key,
                get_mp_api_key_source,
                has_mp_api_key,
            )

            removed = delete_mp_api_key()
            self._server().log_console(
                "dft",
                "Materials Project API key removed" if removed else "MP key delete",
                (
                    "Deleted saved Materials Project API key from settings."
                    if removed
                    else "No saved MP API key found to delete."
                ),
            )
            self._send_json(
                {
                    "deleted": removed,
                    "configured": has_mp_api_key(),
                    "source": get_mp_api_key_source(),
                }
            )
            return
        if len(parts) == 5 and parts[:4] == ["api", "dft", "presets", "custom"]:
            from urllib.parse import unquote

            from baderkit.dft.presets import list_presets_payload

            name = unquote(parts[4]).strip()
            srv = self._server()
            custom = dict(srv.settings.get("customDftPresets") or {})
            if name not in custom:
                self._send_error_json(f"Custom preset '{name}' not found", status=404)
                return
            custom.pop(name, None)
            updates: dict[str, Any] = {"customDftPresets": custom}
            if srv.settings.get("defaultDftPreset") == name:
                updates["defaultDftPreset"] = "efficiency"
            srv.settings = save_settings(updates)
            self._send_json(
                {
                    "presets": list_presets_payload(),
                    "custom_presets": srv.settings.get("customDftPresets") or {},
                    "default_preset": srv.settings.get("defaultDftPreset")
                    or "efficiency",
                }
            )
            return
        if len(parts) == 3 and parts[:2] == ["api", "tabs"]:
            ok = self._server().workspace.close_tab(parts[2])
            if not ok:
                self._send_error_json("Tab not found", status=404)
                return
            self._send_json(self._server().workspace.list_tabs())
            return
        self._send_error_json("Not found", status=404)

    def _serve_static(self, req_path: str) -> None:
        static_dir = self._server().static_dir.resolve()
        rel = req_path.lstrip("/") or "index.html"
        target = (static_dir / rel).resolve()
        if not str(target).startswith(str(static_dir)) or not target.is_file():
            target = static_dir / "index.html"
        if not target.is_file():
            self._send_error_json("Static frontend not found", status=404)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        extra: dict[str, str] = {}
        if target.name == "index.html":
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site != "cross-site" and self._is_local_host():
                extra["Set-Cookie"] = (
                    f"baderkit_session={self._server().auth_token}; "
                    "HttpOnly; SameSite=Strict; Path=/"
                )
        self._send_bytes(
            target.read_bytes(),
            content_type=ctype or "application/octet-stream",
            extra_headers=extra or None,
        )

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        allowed = self._allowed_origin()
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        self.end_headers()
        q = self._server().events.subscribe()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=15.0)
                    data = json.dumps(_json_safe(msg))
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self._server().events.unsubscribe(q)

    def _handle_api_get(self, path: str, query: dict[str, list[str]]) -> None:
        srv = self._server()
        ws = srv.workspace
        try:
            if path == "/api/events":
                self._handle_sse()
                return
            if path == "/api/memory":
                self._send_json(ws.memory_status())
                return
            if path == "/api/settings":
                self._send_json(srv.public_settings())
                return
            if path == "/api/console":
                self._send_json({"entries": ws.get_console()})
                return
            if path == "/api/fs/list":
                raw_path = (query.get("path") or [""])[0]
                target = (
                    Path(raw_path).expanduser()
                    if raw_path
                    else Path(srv.settings.get("lastBrowseDir") or Path.cwd())
                )
                if not target.exists():
                    target = Path.home()
                if target.is_file():
                    target = target.parent
                target = target.resolve()
                entries = []
                try:
                    for item in target.iterdir():
                        try:
                            st = item.stat()
                            entries.append(
                                {
                                    "name": item.name,
                                    "path": str(item),
                                    "is_dir": item.is_dir(),
                                    "size": 0 if item.is_dir() else int(st.st_size),
                                    "mtime": float(st.st_mtime),
                                }
                            )
                        except OSError:
                            continue
                except PermissionError:
                    pass
                entries.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
                roots = [str(target.anchor)] if target.anchor else ["/"]
                if target.drive:
                    import string

                    roots = [
                        f"{d}:\\"
                        for d in string.ascii_uppercase
                        if Path(f"{d}:\\").exists()
                    ]
                parent = str(target.parent) if target.parent != target else None
                srv.settings = save_settings({"lastBrowseDir": str(target)})
                self._send_json(
                    {
                        "path": str(target),
                        "parent": parent,
                        "home": str(Path.home()),
                        "cwd": str(Path.cwd()),
                        "roots": roots,
                        "entries": entries,
                    }
                )
                return
            if path == "/api/fs/scan-dir":
                self._send_json(self._scan_calc_dir(query))
                return
            if path == "/api/tabs":
                self._send_json(ws.list_tabs())
                return
            if path == "/api/jobs":
                self._send_json({"jobs": srv.jobs.list_jobs()})
                return
            if path.startswith("/api/jobs/"):
                job = srv.jobs.get(path.split("/")[3])
                if job is None:
                    self._send_error_json("Job not found", status=404)
                else:
                    self._send_json(job.to_dict())
                return
            if path == "/api/dft/status":
                from baderkit.dft.installer import get_engine_status

                self._send_json(get_engine_status())
                return
            if path == "/api/dft/mp/index/status":
                from baderkit.dft.mp_index import get_index_status

                self._send_json(get_index_status())
                return
            if path == "/api/dft/presets":
                from baderkit.dft.presets import list_presets_payload

                self._send_json(
                    {
                        "presets": list_presets_payload(),
                        "custom_presets": srv.settings.get("customDftPresets") or {},
                        "default_preset": srv.settings.get("defaultDftPreset")
                        or "efficiency",
                    }
                )
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4 and parts[:2] == ["api", "tabs"]:
                tab_id = parts[2]
                sub = "/".join(parts[3:])
                tab = ws.get_tab(tab_id, hydrate=True)
                if sub == "results":
                    self._send_json(
                        {
                            "tab_id": tab.id,
                            "analysis_type": tab.analysis_type,
                            "summary": tab.summary,
                            "tables": tab.tables,
                        }
                    )
                    return
                if sub == "scene":
                    self._send_json(tab.scene.to_dict())
                    return
                if sub == "geometry/atoms":
                    if tab.grid_keys:
                        struct = ws.get_grid(tab, "reference_grid").structure
                    elif tab.structure is not None:
                        struct = tab.structure
                    else:
                        self._send_json(
                            {
                                "lattice": [],
                                "lattice_edges": [],
                                "atoms": [],
                                "species_defaults": [],
                                "bonds": [],
                                "polyhedra": [],
                                "center": [0.0, 0.0, 0.0],
                            }
                        )
                        return
                    geom = build_atoms_and_bonds(
                        structure=struct,
                        atom_style=tab.scene.atoms,
                        bond_style=tab.scene.bonds,
                        bounds=tab.scene.bounds,
                        polyhedra_style=tab.scene.polyhedra,
                    )
                    self._send_json(geom)
                    return
                if sub == "meshes/surface":
                    if not tab.grid_keys:
                        self._send_bytes(
                            MeshBuffer.empty().to_binary(),
                            content_type="application/octet-stream",
                            extra_headers={"X-Vertices": "0", "X-Triangles": "0"},
                        )
                        return
                    layer_id = (query.get("layer") or ["primary"])[0]
                    preview = (query.get("preview") or ["0"])[0] == "1"
                    layer = next(
                        (s for s in tab.scene.surfaces if s.id == layer_id),
                        tab.scene.surfaces[0],
                    )
                    grid = ws.get_grid(tab, layer.grid_name)
                    mask = _compute_basin_mask(tab, grid)
                    iso = float((query.get("iso") or [layer.iso_value])[0])
                    ds = max(2, layer.downsample) if preview else layer.downsample
                    smooth_iters = int(
                        (query.get("smooth") or [layer.smooth_iterations])[0]
                    )
                    upsample = int((query.get("upsample") or [layer.upsample])[0])
                    caps_param = (query.get("caps") or [None])[0]
                    cap_boundary = (
                        layer.show_caps
                        if caps_param is None
                        else caps_param in ("1", "true", "True")
                    )
                    surface_param = (query.get("surface") or [None])[0]
                    include_surface = (
                        layer.visible
                        if surface_param is None
                        else surface_param in ("1", "true", "True")
                    )
                    cap_mode = (query.get("cap_mode") or [layer.cap_color_mode])[0]
                    want_cap_scalars = bool(cap_mode == "colormap" and cap_boundary)
                    with _ANALYSIS_LOCK:
                        mesh = build_isosurface(
                            grid,
                            iso_value=iso,
                            mask=mask,
                            smooth=(
                                False
                                if preview
                                else (layer.smooth and smooth_iters > 0)
                            ),
                            smooth_iterations=0 if preview else smooth_iters,
                            cap_boundary=cap_boundary,
                            downsample=ds,
                            upsample=1 if preview else upsample,
                            include_cap_scalars=want_cap_scalars,
                            include_surface=include_surface,
                            bounds=tab.scene.bounds,
                        )
                    meta_entry = ws.grid_store.get_entry(
                        tab.grid_keys.get(layer.grid_name) or ""
                    )
                    if (
                        meta_entry is not None
                        and "min" in meta_entry.meta
                        and "max" in meta_entry.meta
                    ):
                        grid_min = float(meta_entry.meta["min"])
                        grid_max = float(meta_entry.meta["max"])
                    else:
                        grid_min = float(grid.total.min())
                        grid_max = float(grid.total.max())
                    extra_headers = {
                        "X-Vertices": str(mesh.n_vertices),
                        "X-Triangles": str(mesh.n_triangles),
                        "X-Grid-Min": str(grid_min),
                        "X-Grid-Max": str(grid_max),
                    }
                    if mesh.scalars is not None and mesh.scalars.size > 0:
                        finite = mesh.scalars[np.isfinite(mesh.scalars)]
                        if finite.size > 0:
                            extra_headers["X-Scalar-Min"] = str(float(finite.min()))
                            extra_headers["X-Scalar-Max"] = str(float(finite.max()))
                        else:
                            extra_headers["X-Scalar-Min"] = str(float(iso))
                            extra_headers["X-Scalar-Max"] = str(grid_max)
                    self._send_bytes(
                        mesh.to_binary(),
                        content_type="application/octet-stream",
                        extra_headers=extra_headers,
                    )
                    return
                if sub == "meshes/voronoi":
                    with _ANALYSIS_LOCK:
                        if tab.analysis is None:
                            planes = []
                        else:
                            b_key = tab.scene.bounds
                            rep = (
                                b_key.a_min,
                                b_key.a_max,
                                b_key.b_min,
                                b_key.b_max,
                                b_key.c_min,
                                b_key.c_max,
                                b_key.repeat_overlays,
                            )
                            if (
                                tab._voronoi_cache is None
                                or getattr(tab, "_voronoi_bkey", None) != rep
                            ):
                                tab._voronoi_cache = build_voronoi_planes(
                                    tab.analysis, bounds=b_key
                                )
                                tab._voronoi_bkey = rep
                            planes = tab._voronoi_cache
                    self._send_json({"planes": planes})
                    return
                if sub == "meshes/critical-points":
                    with _ANALYSIS_LOCK:
                        if tab.analysis is None:
                            pts = {"points": []}
                        else:
                            b_key = tab.scene.bounds
                            rep = (
                                b_key.a_min,
                                b_key.a_max,
                                b_key.b_min,
                                b_key.b_max,
                                b_key.c_min,
                                b_key.c_max,
                                b_key.repeat_overlays,
                            )
                            if (
                                tab._cp_cache is None
                                or getattr(tab, "_cp_bkey", None) != rep
                            ):
                                tab._cp_cache = build_critical_points(
                                    tab.analysis, bounds=b_key
                                )
                                tab._cp_bkey = rep
                            pts = tab._cp_cache
                    self._send_json(pts)
                    return
                if sub == "meshes/manifold":
                    mf_kind = (query.get("kind") or ["zero_flux"])[0]
                    if mf_kind not in ("zero_flux", "minima_walls"):
                        mf_kind = "zero_flux"
                    with _ANALYSIS_LOCK:
                        if tab.analysis is None:
                            mesh = MeshBuffer.empty()
                        else:
                            b_key = tab.scene.bounds
                            rep = (
                                mf_kind,
                                b_key.a_min,
                                b_key.a_max,
                                b_key.b_min,
                                b_key.b_max,
                                b_key.c_min,
                                b_key.c_max,
                                b_key.repeat_overlays,
                            )
                            if rep not in tab._manifold_cache:
                                tab._manifold_cache[rep] = build_manifold_surface(
                                    tab.analysis, manifold=mf_kind, bounds=b_key
                                )
                            mesh = tab._manifold_cache[rep]
                    self._send_bytes(
                        mesh.to_binary(),
                        content_type="application/octet-stream",
                        extra_headers={
                            "X-Vertices": str(mesh.n_vertices),
                            "X-Triangles": str(mesh.n_triangles),
                        },
                    )
                    return
                if sub == "profile":
                    s0 = int((query.get("site0") or ["0"])[0])
                    s1 = int((query.get("site1") or ["1"])[0])
                    n_pts = max(8, min(500, int((query.get("n") or ["100"])[0])))
                    grid_name = (query.get("grid") or ["reference_grid"])[0]
                    grid = ws.get_grid(tab, grid_name)
                    struct = grid.structure
                    f0 = np.asarray(struct[s0].frac_coords, dtype=np.float64)
                    f1 = np.asarray(struct[s1].frac_coords, dtype=np.float64)
                    df = f1 - f0 - np.round(f1 - f0)
                    ts = np.linspace(0.0, 1.0, n_pts)
                    fracs = (f0[None, :] + ts[:, None] * df[None, :]) % 1.0
                    dist_total = float(
                        np.linalg.norm(df @ np.asarray(grid.matrix, dtype=np.float64))
                    )
                    with _ANALYSIS_LOCK:
                        vals = grid.values_at(fracs, method="linear")
                    profile = {
                        "site0": s0,
                        "site1": s1,
                        "label0": getattr(struct[s0], "label", f"Site {s0}"),
                        "label1": getattr(struct[s1], "label", f"Site {s1}"),
                        "grid_name": grid_name,
                        "distances": (ts * dist_total).tolist(),
                        "values": vals.tolist(),
                        "distance_total": dist_total,
                    }
                    srv.log_console(
                        "profile",
                        f"1D Profile {profile['label0']} → {profile['label1']} — {tab.title}",
                        f"distance={dist_total:.4f} Å, points={n_pts}, grid={grid_name}, "
                        f"min={float(np.min(vals)):.5g}, max={float(np.max(vals)):.5g}",
                        tab_id=tab.id,
                        meta={
                            "label0": profile["label0"],
                            "label1": profile["label1"],
                            "distance_total": dist_total,
                        },
                        payload=profile,
                    )
                    self._send_json(profile)
                    return
                if sub == "slice":
                    h = int((query.get("h") or ["0"])[0])
                    k = int((query.get("k") or ["0"])[0])
                    l = int((query.get("l") or ["1"])[0])
                    offset = float((query.get("offset") or ["0.5"])[0])
                    res = int((query.get("res") or ["200"])[0])
                    contours = int((query.get("contours") or ["8"])[0])
                    cmap = (query.get("cmap") or ["viridis"])[0]
                    rev_cmap = (query.get("reverse") or ["0"])[0] == "1"
                    style = (query.get("style") or ["heatmap"])[0]
                    log_c = (query.get("log") or ["0"])[0] in ("1", "true", "True")
                    topo = (query.get("topo") or ["0"])[0] in ("1", "true", "True")
                    clip = (query.get("clip") or ["1"])[0] not in (
                        "0",
                        "false",
                        "False",
                    )
                    plane_tol = float((query.get("plane_tol") or ["0.55"])[0])
                    record = (query.get("record") or ["1"])[0] not in (
                        "0",
                        "false",
                        "False",
                    )
                    grid_name = (query.get("grid") or ["reference_grid"])[0]
                    grid = ws.get_grid(tab, grid_name)
                    with _ANALYSIS_LOCK:
                        sl = build_slice_plane(
                            grid,
                            hkl=(h, k, l),
                            offset=offset,
                            resolution=res,
                            contour_levels=contours,
                            log_contours=log_c,
                            analysis=tab.analysis if topo else None,
                            include_topology=topo,
                            plane_tol=plane_tol,
                            clip_to_cell=clip,
                        )
                    sl["cmap"] = cmap
                    sl["reverse_cmap"] = rev_cmap
                    sl["grid_name"] = grid_name
                    sl["style"] = style
                    sl["include_topology"] = topo
                    if record:
                        srv.log_console(
                            "slice",
                            f"2D Slice ({h} {k} {l}) @ {offset:.2f} — {tab.title}",
                            f"Plane ({h} {k} {l}), offset={offset:.2f}, grid={grid_name}, "
                            f"style={style}, res={res}x{res}, min={sl['min']:.5g}, max={sl['max']:.5g}",
                            tab_id=tab.id,
                            meta={
                                "hkl": [h, k, l],
                                "offset": offset,
                                "min": sl["min"],
                                "max": sl["max"],
                                "cmap": cmap,
                                "style": style,
                                "log_contours": log_c,
                            },
                            payload=sl,
                        )
                    self._send_json(sl)
                    return

            self._send_error_json("Not found", status=404)
        except KeyError as exc:
            msg = str(exc)
            if _should_log_api_error(path):
                srv.log_console("error", f"Request failed: {path}", msg)
            self._send_error_json(msg, status=404)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if _should_log_api_error(path):
                srv.log_console("error", f"Request failed: {path}", msg)
            self._send_error_json(msg, status=400)

    def _handle_api_post(self, path: str, body: dict[str, Any]) -> None:
        srv = self._server()
        ws = srv.workspace

        if path == "/api/shutdown":
            self._send_json({"status": "shutting_down"})
            threading.Thread(target=srv.shutdown, daemon=True).start()
            return
        if path == "/api/settings/reset":
            srv.settings = reset_settings()
            ws.governor.max_ram_mb = float(srv.settings["maxRamMb"])
            self._send_json(srv.public_settings())
            return
        if path == "/api/export/image":
            self._handle_export_image(body)
            return
        if path == "/api/export/table":
            self._handle_export_table(body)
            return
        if path == "/api/console/clear":
            ws.clear_console()
            srv.events.publish("console_clear", {})
            self._send_json({"entries": []})
            return
        if path == "/api/console/append":
            entry = srv.log_console(
                kind=str(body.get("kind", "info")),
                title=str(body.get("title", "Note")),
                text=str(body.get("text", "")),
                tab_id=body.get("tab_id"),
            )
            self._send_json(entry)
            return
        if path == "/api/memory/budget":
            ws.governor.max_ram_mb = max(64.0, float(body.get("budget_mb", 1536.0)))
            res = ws.governor.enforce(
                ws,
                active_tab_id=ws.active_tab_id,
                force=bool(body.get("force_spill", False)),
            )
            self._send_json(res)
            return
        if path == "/api/tabs/open":
            tab = ws.open_grid_tab(
                charge_path=body["charge_path"],
                reference_path=body.get("reference_path") or None,
                total_path=body.get("total_path") or None,
                title=body.get("title") or None,
                total_only=bool(body.get("total_only", True)),
            )
            srv.log_console(
                "file",
                f"Opened {tab.title}",
                f"charge={body['charge_path']}"
                + (
                    f"\nreference={body['reference_path']}"
                    if body.get("reference_path")
                    else ""
                )
                + (f"\ntotal={body['total_path']}" if body.get("total_path") else ""),
                tab_id=tab.id,
            )
            self._send_json(
                {"tab": tab.to_meta_dict(ws.grid_store), "workspace": ws.list_tabs()}
            )
            return
        if path == "/api/tabs/open-structure":
            import tempfile

            from baderkit.dft.mp_client import fetch_structure
            from baderkit.toolkit.structure import Structure

            mp_id = (
                str(body.get("material_id") or body.get("mp_id") or "").strip() or None
            )
            raw_path = str(body.get("path") or "").strip()
            title = str(body.get("title") or "").strip() or None
            calc_dir = None

            if mp_id:
                struct = fetch_structure(mp_id, api_key=body.get("api_key") or None)
                formula = struct.composition.reduced_formula
                title = title or f"{formula} ({mp_id})"
            elif raw_path:
                p = Path(raw_path).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"Structure file not found: {p}")
                calc_dir = str(p.resolve().parent)
                if p.suffix.lower() == ".json":
                    struct = Structure.from_dict(
                        json.loads(p.read_text(encoding="utf-8"))
                    )
                else:
                    struct = Structure.from_file(str(p))
                title = title or p.name
            elif body.get("structure"):
                struct = Structure.from_dict(body["structure"])
            else:
                filename = Path(str(body.get("filename") or "POSCAR")).name
                content = body.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        "Provide material_id, path, structure, or uploaded file content."
                    )
                if filename.lower().endswith(".json"):
                    struct = Structure.from_dict(json.loads(content))
                else:
                    with tempfile.TemporaryDirectory(prefix="bk_struct_") as td:
                        tmp_file = Path(td) / filename
                        tmp_file.write_text(content, encoding="utf-8")
                        struct = Structure.from_file(str(tmp_file))
                title = title or filename

            tab = ws.open_structure_tab(
                structure=struct,
                title=title,
                mp_id=mp_id,
                calc_dir=calc_dir,
            )
            srv.log_console(
                "file",
                f"Opened structure {tab.title}",
                f"formula={struct.composition.reduced_formula}, nsites={len(struct)}"
                + (f", mp_id={mp_id}" if mp_id else ""),
                tab_id=tab.id,
            )
            self._send_json(
                {"tab": tab.to_meta_dict(ws.grid_store), "workspace": ws.list_tabs()}
            )
            return
        if path == "/api/workspace/save":
            out = save_workspace_bkit(
                ws, body["filename"], embed_grids=bool(body.get("embed_grids", False))
            )
            srv.log_console("workspace", "Saved project", f"Saved workspace to {out}")
            self._send_json({"path": str(out)})
            return
        if path == "/api/workspace/load":
            res = load_workspace_bkit(ws, body["filename"])
            srv.log_console(
                "workspace",
                "Loaded project",
                f"Loaded {len(res['restored_tabs'])} tab(s) from {body['filename']}",
            )
            res["console_log"] = ws.get_console()
            self._send_json(res)
            return
        if path == "/api/grid/op":
            req_body = dict(body)
            if not str(req_body.get("input1") or "").strip() and req_body.get("tab_id"):
                t_obj = ws.get_tab(str(req_body["tab_id"]), hydrate=True)
                rk = t_obj.grid_keys.get("charge_grid") or next(
                    iter(t_obj.grid_keys.values()), None
                )
                entry = ws.grid_store.get_entry(rk) if rk else None
                if entry and entry.path:
                    req_body["input1"] = entry.path
            if not str(req_body.get("input1") or "").strip():
                raise ValueError("Provide Input 1 or open a grid file first.")
            in1_p = Path(str(req_body["input1"])).expanduser()
            if not str(req_body.get("output") or "").strip():
                op_name = str(req_body.get("op") or "out").strip().lower()
                out_dir = (
                    in1_p.parent
                    if in1_p.parent.exists()
                    else get_default_output_dir(srv.settings)
                )
                req_body["output"] = str(
                    out_dir / f"{in1_p.stem}_{op_name}{in1_p.suffix}"
                )
            res = self._handle_grid_op(req_body)
            op = req_body.get("op", "grid")
            opened_tabs = []
            if req_body.get("open_tab", True):
                out_paths = (
                    list(res["outputs"])
                    if "outputs" in res
                    else ([res["output"]] if res.get("output") else [])
                )
                for p in out_paths:
                    if p and Path(p).exists():
                        tab = ws.open_grid_tab(
                            charge_path=p,
                            title=f"{Path(p).name} ({op})",
                            total_only=bool(req_body.get("total_only", True)),
                        )
                        opened_tabs.append(tab.to_meta_dict(ws.grid_store))
            srv.log_console(
                "grid",
                f"Preprocess: {op}",
                f"{req_body.get('input1')} -> {res.get('output') or res.get('outputs')}"
                + (f"\nOpened {len(opened_tabs)} new tab(s)." if opened_tabs else ""),
            )
            payload = dict(res)
            payload["opened_tabs"] = opened_tabs
            payload["workspace"] = ws.list_tabs()
            self._send_json(payload)
            return
        if path == "/api/fs/pick-native":
            mode = str(body.get("mode") or "dir")
            init_dir = body.get("initial_dir") or srv.settings.get("lastBrowseDir")
            title = body.get("title") or None
            result = _pick_native_dialog(mode=mode, initial_dir=init_dir, title=title)
            if result.get("path"):
                picked = Path(result["path"]).expanduser()
                bdir = picked if picked.is_dir() else picked.parent
                srv.settings = save_settings({"lastBrowseDir": str(bdir)})
            self._send_json(result)
            return
        if path == "/api/dft/mp/search":
            from baderkit.dft.mp_index import search_materials_fast

            def _opt_float(key: str) -> float | None:
                v = body.get(key)
                if v is None or str(v).strip() == "":
                    return None
                return float(v)

            def _opt_int(key: str) -> int | None:
                v = body.get(key)
                if v is None or str(v).strip() == "":
                    return None
                return int(v)

            out = search_materials_fast(
                query=body.get("query", ""),
                api_key=body.get("api_key") or None,
                elements=body.get("elements") or None,
                exclude_elements=body.get("exclude_elements") or None,
                energy_above_hull_max=_opt_float("energy_above_hull_max"),
                band_gap_min=_opt_float("band_gap_min"),
                band_gap_max=_opt_float("band_gap_max"),
                nsites_max=_opt_int("nsites_max"),
                crystal_system=body.get("crystal_system") or None,
                sort_by=str(body.get("sort_by") or "energy_above_hull"),
                page=int(body.get("page", 1)),
                per_page=int(body.get("per_page", body.get("limit", 15))),
                force_live=bool(body.get("force_live", False)),
            )
            self._send_json(out)
            return
        if path == "/api/dft/mp/index/check":
            from baderkit.dft.mp_index import check_index_updates

            info = check_index_updates(api_key=body.get("api_key") or None)
            self._send_json(info)
            return
        if path == "/api/dft/presets/custom":
            from baderkit.dft.presets import list_presets_payload

            name = str(body.get("name") or "").strip()
            if not name:
                self._send_error_json("Preset name is required", status=400)
                return
            p_settings = body.get("settings")
            if not isinstance(p_settings, dict):
                self._send_error_json("Preset settings must be an object", status=400)
                return
            custom = dict(srv.settings.get("customDftPresets") or {})
            custom[name] = p_settings
            updates: dict[str, Any] = {"customDftPresets": custom}
            if body.get("set_default"):
                updates["defaultDftPreset"] = name
            srv.settings = save_settings(updates)
            srv.log_console(
                "dft",
                f"Saved custom DFT preset: {name}",
                f"Set as default: {bool(body.get('set_default'))}",
            )
            self._send_json(
                {
                    "presets": list_presets_payload(),
                    "custom_presets": srv.settings.get("customDftPresets") or {},
                    "default_preset": srv.settings.get("defaultDftPreset")
                    or "efficiency",
                }
            )
            return
        if path == "/api/dft/presets/default":
            from baderkit.dft.presets import DFT_PRESETS, list_presets_payload

            name = str(body.get("name") or "").strip()
            custom = dict(srv.settings.get("customDftPresets") or {})
            if name not in DFT_PRESETS and name not in custom:
                self._send_error_json(f"Unknown DFT preset '{name}'", status=400)
                return
            srv.settings = save_settings({"defaultDftPreset": name})
            self._send_json(
                {
                    "presets": list_presets_payload(),
                    "custom_presets": custom,
                    "default_preset": name,
                }
            )
            return
        if path == "/api/dft/mp/index/rebuild":
            from baderkit.dft.mp_index import build_mp_index

            max_entries = int(body.get("max_entries", 0))
            workers = max(1, min(int(body.get("workers", 6)), 10))
            api_key = body.get("api_key") or None
            job = srv.jobs.submit(
                kind="mp_index",
                fn=lambda report, cancel: build_mp_index(
                    api_key=api_key,
                    max_entries=max_entries,
                    workers=workers,
                    progress_cb=report,
                    cancel_event=cancel,
                ),
            )
            desc = (
                f"Downloading full Materials Project catalog ({workers} parallel workers)..."
                if max_entries <= 0
                else f"Downloading up to {max_entries:,} entries ({workers} parallel workers)..."
            )
            srv.log_console("dft", "Building offline MP index", desc)
            self._send_json({"job": job.to_dict()}, status=202)
            return
        if path == "/api/dft/mp/structure":
            from baderkit.dft.mp_client import fetch_structure

            struct = fetch_structure(
                material_id=body["material_id"],
                api_key=body.get("api_key") or None,
            )
            self._send_json(
                {"material_id": body["material_id"], "structure": struct.as_dict()}
            )
            return
        if path == "/api/dft/mp-key":
            from baderkit.dft.config import (
                get_mp_api_key_source,
                save_mp_api_key,
            )

            api_key = str(body.get("api_key") or "").strip()
            if not api_key:
                self._send_error_json("API key cannot be empty", status=400)
                return
            where = save_mp_api_key(api_key)
            srv.log_console(
                "dft",
                "Materials Project API key saved",
                f"Saved API key securely ({where}). It can only be removed in File → Settings.",
            )
            self._send_json(
                {
                    "configured": True,
                    "source": get_mp_api_key_source(),
                    "location": where,
                }
            )
            return
        if path == "/api/dft/engine-path":
            from baderkit.dft.installer import get_engine_status

            engine = str(body.get("engine") or "").strip().lower()
            if engine not in ("qe", "gpaw", "vasp"):
                self._send_error_json(
                    "engine must be 'qe', 'gpaw', or 'vasp'", status=400
                )
                return
            key_name = (
                "qePath"
                if engine == "qe"
                else ("gpawPath" if engine == "gpaw" else "vaspPath")
            )
            val = str(body.get("path") or "").strip()
            updates: dict[str, Any] = {key_name: val}
            if engine == "vasp" and "potcar_dir" in body:
                updates["vaspPotcarDir"] = str(body.get("potcar_dir") or "").strip()
            srv.settings = save_settings(updates)
            srv.log_console(
                "dft",
                f"Updated {engine.upper()} path",
                ", ".join(f"{k} = {v or '(auto-detect)'}" for k, v in updates.items()),
            )
            self._send_json(
                {
                    "settings": srv.public_settings(),
                    "status": get_engine_status(),
                }
            )
            return
        if path == "/api/dft/install":
            from baderkit.dft.installer import install_engine

            engine = body.get("engine", "qe")
            install_dir = str(body.get("install_dir") or "").strip() or None
            job = srv.jobs.submit(
                kind=f"dft_install:{engine}",
                fn=lambda report, cancel: install_engine(
                    engine=engine,
                    install_dir=install_dir,
                    progress_cb=report,
                    cancel_event=cancel,
                ),
            )
            srv.log_console(
                "dft",
                f"Installing {engine.upper()}",
                f"Target directory: {install_dir or '(default ~/.baderkit/envs)'}",
            )
            self._send_json({"job": job.to_dict()}, status=202)
            return
        if path == "/api/dft/structures/parse":
            import tempfile

            from baderkit.toolkit.structure import Structure

            raw_path = str(body.get("path") or "").strip()
            if raw_path:
                p = Path(raw_path).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"Structure file not found: {p}")
                label = p.name
                if p.suffix.lower() == ".json":
                    data = json.loads(p.read_text(encoding="utf-8"))
                    struct = Structure.from_dict(data)
                else:
                    struct = Structure.from_file(str(p))
            else:
                filename = Path(str(body.get("filename") or "POSCAR")).name
                content = body.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Uploaded structure file content is empty.")
                label = filename
                if filename.lower().endswith(".json"):
                    data = json.loads(content)
                    struct = Structure.from_dict(data)
                else:
                    with tempfile.TemporaryDirectory(prefix="bk_struct_") as td:
                        tmp_file = Path(td) / filename
                        tmp_file.write_text(content, encoding="utf-8")
                        struct = Structure.from_file(str(tmp_file))

            self._send_json(
                {
                    "label": label,
                    "formula": struct.composition.reduced_formula,
                    "nsites": len(struct),
                    "structure": struct.as_dict(),
                }
            )
            return
        if path == "/api/dft/run":
            from baderkit.dft.pipeline import (
                run_automated_analysis,
                run_dft_calculation,
            )
            from baderkit.toolkit.structure import Structure

            run_analysis = bool(body.get("run_analysis", False))
            raw_items = body.get("items")
            raw_ids = body.get("material_ids")
            material_ids = (
                [str(x).strip() for x in raw_ids if str(x).strip()]
                if isinstance(raw_ids, list)
                else []
            )
            if not material_ids and body.get("material_id"):
                material_ids = [str(body["material_id"]).strip()]

            def _job_fn(report, cancel):
                struct_dict = body.get("structure")
                api_key = body.get("api_key") or None
                engine = body.get("engine", "qe")
                preset = body.get("preset", "efficiency")
                dft_settings = body.get("dft_settings") or None
                raw_workdir = str(body.get("workdir") or "").strip()

                targets: list[tuple[Any, str | None, str | None]] = []
                source_tab = None
                req_tab_id = str(body.get("tab_id") or "").strip() or None
                if isinstance(raw_items, list) and raw_items:
                    for it in raw_items:
                        if not isinstance(it, dict):
                            continue
                        lbl = str(it.get("label") or "").strip() or None
                        if it.get("structure"):
                            targets.append(
                                (Structure.from_dict(it["structure"]), None, lbl)
                            )
                        elif it.get("material_id"):
                            mid_v = str(it["material_id"]).strip()
                            targets.append((None, mid_v, lbl or mid_v))
                elif material_ids:
                    targets = [(None, mid, mid) for mid in material_ids]
                elif struct_dict:
                    targets = [(Structure.from_dict(struct_dict), None, None)]
                elif req_tab_id:
                    source_tab = ws.get_tab(req_tab_id, hydrate=True)
                    if source_tab.structure is not None:
                        st_obj = source_tab.structure
                    elif source_tab.grid_keys:
                        st_obj = ws.get_grid(source_tab, "reference_grid").structure
                    else:
                        raise ValueError("Active viewport tab has no structure loaded.")
                    targets = [(st_obj, None, source_tab.mp_id or source_tab.title)]
                else:
                    raise ValueError(
                        "No structure available. Open a structure from Materials Project or upload a file first."
                    )

                n_total = len(targets)
                created_tabs: list[dict[str, Any]] = []
                errors: list[dict[str, str]] = []

                for idx, (struct, mid, custom_lbl) in enumerate(targets, start=1):
                    if cancel.is_set():
                        break
                    label = (
                        custom_lbl
                        or mid
                        or (struct.formula if struct else f"calc_{idx}")
                    )
                    base_prog = (idx - 1) / max(1, n_total)
                    span = 1.0 / max(1, n_total)

                    def _sub_report(
                        p: float, msg: str = "", _b=base_prog, _s=span, _l=label, _i=idx
                    ):
                        prefix = f"[{_i}/{n_total} {_l}] " if n_total > 1 else ""
                        report(
                            _b + float(p) * _s,
                            f"{prefix}{msg}" if msg else prefix.strip(),
                        )

                    if raw_workdir and n_total == 1:
                        workdir = raw_workdir
                    else:
                        base_out = (
                            Path(raw_workdir).expanduser()
                            if raw_workdir
                            else get_default_output_dir(srv.settings)
                        )
                        base_out.mkdir(parents=True, exist_ok=True)
                        tag = str(label).replace(" ", "_").replace("/", "_")
                        stamp = time.strftime("%Y%m%d_%H%M%S")
                        target_dir = base_out / f"{tag}_{engine}_{stamp}"
                        target_dir.mkdir(parents=True, exist_ok=True)
                        workdir = str(target_dir)

                    try:
                        if run_analysis:
                            result = run_automated_analysis(
                                structure=struct,
                                material_id=mid,
                                api_key=api_key,
                                engine=engine,
                                preset=preset,
                                analysis_type=body.get("analysis_type", "bader"),
                                workdir=workdir,
                                progress_cb=_sub_report,
                                cancel_event=cancel,
                                dft_settings=dft_settings,
                            )
                            tab = ws.open_in_memory_grids(
                                charge_grid=result.pseudo_charge_grid,
                                total_charge_grid=result.ae_charge_grid,
                                reference_grid=result.reference_grid,
                                title=f"{result.formula} ({result.engine})",
                                analysis=result.analysis,
                                analysis_type=result.analysis_type,
                            )
                            srv.log_console(
                                "dft",
                                f"DFT + {result.analysis_type} — {result.formula}",
                                f"Engine={result.engine}, preset={result.preset}, workdir={result.dft_result.workdir}",
                                tab_id=tab.id,
                            )
                            created_tabs.append(
                                {"tab_id": tab.id, "formula": result.formula}
                            )
                        else:
                            result = run_dft_calculation(
                                structure=struct,
                                material_id=mid,
                                api_key=api_key,
                                engine=engine,
                                preset=preset,
                                workdir=workdir,
                                progress_cb=_sub_report,
                                cancel_event=cancel,
                                dft_settings=dft_settings,
                            )
                            if (
                                source_tab is not None
                                and n_total == 1
                                and not source_tab.grid_keys
                            ):
                                tab = ws.attach_in_memory_grids(
                                    source_tab,
                                    charge_grid=result.pseudo_charge_grid,
                                    total_charge_grid=result.ae_charge_grid,
                                    reference_grid=result.ae_charge_grid,
                                    title=f"{result.formula} ({result.engine})",
                                    calc_dir=str(result.dft_result.workdir),
                                )
                            else:
                                tab = ws.open_in_memory_grids(
                                    charge_grid=result.pseudo_charge_grid,
                                    total_charge_grid=result.ae_charge_grid,
                                    reference_grid=result.ae_charge_grid,
                                    title=f"{result.formula} ({result.engine})",
                                )
                            e_str = (
                                f"{result.dft_result.final_energy_ev:.6f} eV"
                                if result.dft_result.final_energy_ev is not None
                                else "N/A"
                            )
                            srv.log_console(
                                "dft",
                                f"DFT charge density — {result.formula} ({result.engine})",
                                f"Preset={result.preset}, final energy={e_str}\n"
                                f"Workdir={result.dft_result.workdir}\n"
                                "Loaded pseudo + AE charge density into viewport (ready for QTAIM analysis).",
                                tab_id=tab.id,
                            )
                            created_tabs.append(
                                {"tab_id": tab.id, "formula": result.formula}
                            )
                    except Exception as exc:
                        if n_total == 1:
                            raise
                        err_msg = f"{type(exc).__name__}: {exc}"
                        errors.append({"id": label, "error": err_msg})
                        srv.log_console(
                            "error",
                            f"DFT failed ({label})",
                            err_msg,
                        )

                if n_total == 1 and created_tabs:
                    return created_tabs[0]
                return {"tabs": created_tabs, "errors": errors}

            job = srv.jobs.submit(kind="dft_run", fn=_job_fn)
            self._send_json({"job": job.to_dict()}, status=202)
            return
        if path == "/api/dft/export-hpc":
            from baderkit.dft.mp_client import fetch_structure
            from baderkit.dft.pipeline import export_hpc_bundle
            from baderkit.toolkit.structure import Structure

            engine = body.get("engine", "qe")
            preset = body.get("preset", "efficiency")
            dft_settings = body.get("dft_settings") or None
            raw_out = str(body.get("out_dir") or "").strip()
            base_out = (
                Path(raw_out).expanduser()
                if raw_out
                else get_default_output_dir(srv.settings)
            )
            raw_items = body.get("items")
            raw_ids = body.get("material_ids")
            material_ids = (
                [str(x).strip() for x in raw_ids if str(x).strip()]
                if isinstance(raw_ids, list)
                else []
            )
            if isinstance(raw_items, list) and raw_items:
                base_out.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out_dirs = []
                for it in raw_items:
                    if not isinstance(it, dict):
                        continue
                    if it.get("structure"):
                        st = Structure.from_dict(it["structure"])
                        raw_lbl = str(it.get("label") or st.formula).replace(" ", "_")
                        tag = f"{raw_lbl}_{st.formula.replace(' ', '_')}"
                    elif it.get("material_id"):
                        mid = str(it["material_id"]).strip()
                        st = fetch_structure(mid, api_key=body.get("api_key") or None)
                        tag = f"{mid}_{st.formula.replace(' ', '_')}"
                    else:
                        continue
                    tag = tag.replace("/", "_")
                    sub = base_out / (f"{tag}_hpc_{stamp}" if not raw_out else tag)
                    exported = export_hpc_bundle(
                        structure=st,
                        out_dir=sub,
                        engine=engine,
                        preset=preset,
                        dft_settings=dft_settings,
                    )
                    out_dirs.append(str(exported))
                self._send_json({"out_dir": str(base_out), "out_dirs": out_dirs})
                return
            if material_ids:
                base_out.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out_dirs = []
                for mid in material_ids:
                    st = fetch_structure(mid, api_key=body.get("api_key") or None)
                    tag = f"{mid}_{st.formula.replace(' ', '_')}"
                    sub = base_out / (f"{tag}_hpc_{stamp}" if not raw_out else tag)
                    exported = export_hpc_bundle(
                        structure=st,
                        out_dir=sub,
                        engine=engine,
                        preset=preset,
                        dft_settings=dft_settings,
                    )
                    out_dirs.append(str(exported))
                self._send_json({"out_dir": str(base_out), "out_dirs": out_dirs})
                return

            if body.get("structure"):
                struct = Structure.from_dict(body["structure"])
            elif body.get("tab_id"):
                t_obj = ws.get_tab(str(body["tab_id"]), hydrate=True)
                if t_obj.structure is not None:
                    struct = t_obj.structure
                elif t_obj.grid_keys:
                    struct = ws.get_grid(t_obj, "reference_grid").structure
                else:
                    raise ValueError("Active viewport tab has no structure loaded.")
            else:
                raise ValueError(
                    "No structure available. Open a structure in the viewer first."
                )
            if raw_out:
                target_out = raw_out
            else:
                base_out.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                tag = struct.formula.replace(" ", "_")
                target_out = str(base_out / f"{tag}_hpc_{stamp}")
            out_dir = export_hpc_bundle(
                structure=struct,
                out_dir=target_out,
                engine=engine,
                preset=preset,
                dft_settings=dft_settings,
            )
            srv.log_console(
                "dft",
                f"Exported HPC Bundle ({engine.upper()})",
                f"Structure={struct.composition.reduced_formula}, preset={preset}\nSaved to {out_dir}",
            )
            self._send_json({"out_dir": str(out_dir)})
            return

        parts = [p for p in path.split("/") if p]
        # POST /api/tabs/{id}/grids — attach, replace, or clear loaded grid roles
        if len(parts) == 4 and parts[:2] == ["api", "tabs"] and parts[3] == "grids":
            tab = ws.get_tab(parts[2], hydrate=False)
            role = str(body.get("role") or "").strip()
            if role not in ("charge_grid", "reference_grid", "total_charge_grid"):
                raise ValueError(
                    "Invalid grid role. Choose charge_grid, reference_grid, or total_charge_grid."
                )
            raw_path = str(body.get("path") or "").strip()
            total_only = bool(body.get("total_only", True))
            if not raw_path:
                if role == "charge_grid":
                    raise ValueError("Cannot remove the primary charge_grid.")
                old_key = tab.grid_keys.pop(role, None)
                if old_key:
                    ws.grid_store.release(old_key)
                if role == "reference_grid" and "charge_grid" in tab.grid_keys:
                    ck = tab.grid_keys["charge_grid"]
                    ws.grid_store.retain(ck)
                    tab.grid_keys["reference_grid"] = ck
                fallback_role = (
                    "reference_grid"
                    if "reference_grid" in tab.grid_keys
                    else "charge_grid"
                )
                for surf in tab.scene.surfaces:
                    if surf.grid_name == role:
                        surf.grid_name = fallback_role
                msg = f"Cleared {role} on {tab.title}"
            else:
                entry = ws.grid_store.load_file(raw_path, total_only=total_only)
                new_key = entry.key
                old_key = tab.grid_keys.get(role)
                if old_key:
                    ws.grid_store.release(old_key)
                tab.grid_keys[role] = new_key
                if role == "charge_grid":
                    tab.kind = "grid"
                    tab.structure = None
                    if "reference_grid" not in tab.grid_keys:
                        ws.grid_store.retain(new_key)
                        tab.grid_keys["reference_grid"] = new_key
                    if tab.scene.surfaces:
                        s0 = tab.scene.surfaces[0]
                        if s0.grid_name not in tab.grid_keys:
                            s0.grid_name = "reference_grid"
                        gmin, gmax = float(entry.meta["min"]), float(entry.meta["max"])
                        if np.isfinite(gmin) and np.isfinite(gmax) and gmax > gmin:
                            s0.iso_value = float(gmin + 0.25 * (gmax - gmin))
                        s0.visible = True
                msg = (
                    f"Set {role} = {Path(raw_path).name} (shape {entry.meta['shape']})"
                )
            # Reset stale analysis state & caches when underlying grids change
            tab.analysis = None
            tab.analysis_type = None
            tab.analysis_params = {}
            tab.summary = {}
            tab.tables = {}
            if tab.grid_keys:
                tab.kind = "grid"
            tab._cp_cache = None
            tab._voronoi_cache = None
            tab._manifold_cache.clear()
            srv.log_console("file", f"Updated Files — {tab.title}", msg)
            self._send_json(
                {
                    "tab": tab.to_meta_dict(ws.grid_store),
                    "workspace": ws.list_tabs(),
                }
            )
            return

        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
            ok = srv.jobs.cancel(parts[2])
            self._send_json({"cancelled": ok}, status=200 if ok else 404)
            return
        if (
            len(parts) == 5
            and parts[:2] == ["api", "tabs"]
            and parts[3:] == ["slice", "fit-atoms"]
        ):
            tab = ws.get_tab(parts[2], hydrate=True)
            if tab.grid_keys:
                struct = ws.get_grid(tab, "reference_grid").structure
            elif tab.structure is not None:
                struct = tab.structure
            else:
                raise ValueError("Tab has no structure loaded.")
            lattice = np.asarray(struct.lattice.matrix, dtype=np.float64)
            positions = body.get("positions")
            if positions:
                pts = np.asarray(positions, dtype=np.float64)
            else:
                idxs = body.get("atom_indices") or []
                pts = np.asarray(
                    [struct[int(i)].coords for i in idxs], dtype=np.float64
                )
            res = fit_plane_to_points(lattice, pts)
            self._send_json(res)
            return
        if len(parts) == 4 and parts[:2] == ["api", "tabs"] and parts[3] == "transform":
            from baderkit.toolkit.transform import transform_structure_and_grids

            tab = ws.get_tab(parts[2], hydrate=True)
            mode = str(body.get("mode") or "conventional").strip().lower()
            custom_mat = body.get("matrix")
            grids_in: dict[str, Grid] = {}
            if tab.grid_keys:
                for role in ("charge_grid", "reference_grid", "total_charge_grid"):
                    if role in tab.grid_keys:
                        grids_in[role] = ws.get_grid(tab, role)
                struct_in = ws.get_grid(tab, "charge_grid").structure
            elif tab.structure is not None:
                struct_in = tab.structure
            else:
                raise ValueError("Active tab has no structure or grid loaded.")

            with _ANALYSIS_LOCK:
                new_struct, new_grids, info = transform_structure_and_grids(
                    struct_in,
                    grids=grids_in or None,
                    mode=mode,
                    custom_matrix=custom_mat,
                )

            title = f"{tab.title} [{mode}]"
            if new_grids:
                new_tab = ws.open_in_memory_grids(
                    charge_grid=new_grids["charge_grid"],
                    reference_grid=new_grids.get("reference_grid"),
                    total_charge_grid=new_grids.get("total_charge_grid"),
                    title=title,
                )
            else:
                new_tab = ws.open_structure_tab(
                    structure=new_struct,
                    title=title,
                    mp_id=tab.mp_id,
                    calc_dir=tab.calc_dir,
                )
            shape_str = (
                f", grid {info['old_shape']} → {info['new_shape']}"
                if info.get("new_shape")
                else ""
            )
            srv.log_console(
                "grid",
                f"Cell Transform ({mode}) — {info['formula']}",
                f"det={info['det']}, vol_ratio={info['vol_ratio']}, nsites={info['nsites']}{shape_str}",
                tab_id=new_tab.id,
            )
            self._send_json(
                {
                    "tab": new_tab.to_meta_dict(ws.grid_store),
                    "workspace": ws.list_tabs(),
                    "info": info,
                }
            )
            return
        if len(parts) == 4 and parts[:2] == ["api", "tabs"]:
            tab_id, action = parts[2], parts[3]
            if action == "activate":
                tab = ws.activate_tab(tab_id)
                self._send_json(
                    {
                        "tab": tab.to_meta_dict(ws.grid_store),
                        "workspace": ws.list_tabs(),
                    }
                )
                return
            if action == "duplicate":
                tab = ws.duplicate_tab(tab_id)
                self._send_json(
                    {
                        "tab": tab.to_meta_dict(ws.grid_store),
                        "workspace": ws.list_tabs(),
                    }
                )
                return
            if action == "analyze":
                tab = ws.get_tab(tab_id, hydrate=True)
                if body.get("sync"):
                    res = _run_analysis_on_tab(tab, ws, body, lambda *a, **kw: None)
                    srv.log_console(
                        "analysis",
                        f"{res['analysis_type']} — {tab.title}",
                        format_analysis_console(
                            res["analysis_type"],
                            tab.tables,
                            tab.summary,
                            tab.analysis_params,
                        ),
                        tab_id=tab.id,
                        meta={
                            "analysis_type": res["analysis_type"],
                            "params": tab.analysis_params,
                            "summary": tab.summary,
                        },
                        tables=tab.tables,
                    )
                    self._send_json(
                        {
                            "result": res,
                            "summary": tab.summary,
                            "tables": tab.tables,
                            "tab": tab.to_meta_dict(ws.grid_store),
                        }
                    )
                else:

                    def _run_and_log(report, _c):
                        res = _run_analysis_on_tab(tab, ws, body, report)
                        srv.log_console(
                            "analysis",
                            f"{res['analysis_type']} — {tab.title}",
                            format_analysis_console(
                                res["analysis_type"],
                                tab.tables,
                                tab.summary,
                                tab.analysis_params,
                            ),
                            tab_id=tab.id,
                            meta={
                                "analysis_type": res["analysis_type"],
                                "params": tab.analysis_params,
                                "summary": tab.summary,
                            },
                            tables=tab.tables,
                        )
                        return res

                    job = srv.jobs.submit(
                        kind=f"analyze:{body.get('analysis_type', 'bader')}",
                        tab_id=tab_id,
                        fn=_run_and_log,
                    )
                    self._send_json({"job": job.to_dict()}, status=202)
                return
            if action == "export":
                tab = ws.get_tab(tab_id, hydrate=True)
                res = self._handle_export(tab, body)
                self._send_json(res)
                return

        self._send_error_json("Not found", status=404)

    def _scan_calc_dir(self, query: dict[str, list[str]]) -> dict[str, Any]:
        """Auto-detect volumetric grid files and pseudopotentials in a directory."""
        from baderkit.global_numba.file_parsers import detect_volume_format
        from baderkit.toolkit.formats import Format

        srv = self._server()
        raw_path = (query.get("path") or [""])[0]
        target = (
            Path(raw_path).expanduser()
            if raw_path
            else Path(srv.settings.get("lastBrowseDir") or Path.cwd())
        )
        if target.is_file():
            target = target.parent
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {target}")
        target = target.resolve()

        skip_names = {
            "POSCAR",
            "CONTCAR",
            "INCAR",
            "KPOINTS",
            "POTCAR",
            "OUTCAR",
            "OSZICAR",
            "EIGENVAL",
            "DOSCAR",
            "PROCAR",
            "IBZKPT",
            "XDATCAR",
            "PCDAT",
            "REPORT",
            "vasprun.xml",
        }
        skip_exts = {
            ".py",
            ".md",
            ".txt",
            ".json",
            ".sh",
            ".slurm",
            ".bkit",
            ".png",
            ".jpg",
            ".jpeg",
            ".pdf",
            ".svg",
            ".webp",
            ".tiff",
            ".bmp",
            ".csv",
            ".tsv",
            ".log",
            ".in",
            ".out",
        }

        def _has_vasp_grid_dims(fpath: Path) -> bool:
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    prev_blank = False
                    for _ in range(600):
                        line = f.readline()
                        if not line:
                            break
                        s = line.strip()
                        if not s:
                            prev_blank = True
                            continue
                        if prev_blank:
                            toks = s.split()
                            if len(toks) == 3 and all(t.isdigit() for t in toks):
                                return all(int(t) > 0 for t in toks)
                            prev_blank = False
            except Exception:
                return False
            return False

        def _role_hint(name: str) -> str:
            up = name.upper()
            if "AECCAR" in up or "CHARGE_AE" in up:
                return "ae"
            if "ELF" in up:
                return "elf"
            if "CHG" in up or "PSEUDO" in up or "RHO" in up:
                return "charge"
            return "grid"

        grids: list[dict[str, Any]] = []
        for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if not item.is_file():
                continue
            name = item.name
            if name in skip_names or name.startswith("."):
                continue
            if item.suffix.lower() in skip_exts:
                continue
            try:
                fmt = detect_volume_format(item)
            except Exception:
                continue
            if fmt == Format.vasp and not _has_vasp_grid_dims(item):
                continue
            try:
                sz = int(item.stat().st_size)
            except OSError:
                sz = 0
            grids.append(
                {
                    "name": name,
                    "path": str(item),
                    "format": fmt.value,
                    "size": sz,
                    "role_hint": _role_hint(name),
                }
            )

        pp_files, vc = detect_pseudopotentials_in_dir(target)
        # Smart defaults
        charge_def = ""
        ref_def = ""
        tot_def = ""
        by_name = {g["name"].upper(): g["path"] for g in grids}
        for cand in ("CHGCAR", "CHARGE_PSEUDO.CUBE", "CHGCAR.CUBE", "CHGCAR.HDF5"):
            if cand in by_name:
                charge_def = by_name[cand]
                break
        if not charge_def and grids:
            charge_def = grids[0]["path"]
        for cand in ("AECCAR_SUM", "CHARGE_AE.CUBE", "ELFCAR"):
            if cand in by_name:
                ref_def = by_name[cand]
                break
        for cand in ("AECCAR_SUM", "CHARGE_AE.CUBE"):
            if cand in by_name:
                tot_def = by_name[cand]
                break

        srv.settings = save_settings({"lastBrowseDir": str(target)})
        return {
            "path": str(target),
            "grids": grids,
            "pseudopotentials": [{"name": Path(p).name, "path": p} for p in pp_files],
            "valence_counts": vc or {},
            "defaults": {
                "charge_path": charge_def,
                "reference_path": ref_def,
                "total_path": tot_def,
            },
        }

    def _handle_grid_op(self, body: dict[str, Any]) -> dict[str, Any]:
        op = body["op"]
        g1 = Grid.from_dynamic(
            body["input1"], total_only=bool(body.get("total_only", True))
        )
        out = Path(body["output"])
        ext_map = {
            ".cube": "cube",
            ".xsf": "xsf",
            ".h5": "hdf5",
            ".hdf5": "hdf5",
        }
        out_fmt = body.get("output_format") or ext_map.get(out.suffix.lower())
        if op in ("sum", "diff", "linear_add"):
            g2 = Grid.from_dynamic(body["input2"])
            scale = -1.0 if op == "diff" else float(body.get("scale", 1.0))
            res = g1.linear_add(g2, scale_factor=scale)
            res.write(out, output_format=out_fmt)
        elif op == "split":
            res_up = g1.split_to_spin()
            res_up[0].write(f"{out}_up", output_format=out_fmt)
            res_up[1].write(f"{out}_down", output_format=out_fmt)
            return {"outputs": [f"{out}_up", f"{out}_down"]}
        elif op == "regrid":
            shape = tuple(int(x) for x in body["new_shape"])
            res = g1.regrid(new_shape=shape)
            res.write(out, output_format=out_fmt)
        elif op == "convert":
            g1.write(out, output_format=out_fmt)
        elif op == "make_elf":
            from baderkit.global_numba.elf_construction import compute_elf_from_grid

            ked = Grid.from_dynamic(body["input2"])
            res = compute_elf_from_grid(g1, ked, spin=bool(body.get("spin", True)))
            res.write(out, output_format=out_fmt)
        else:
            raise ValueError(f"Unsupported grid op: {op}")
        return {"output": str(out)}

    def _handle_export_image(self, body: dict[str, Any]) -> None:
        from PIL import Image, ImageColor

        data_url = str(body.get("data_url") or "")
        if "," in data_url:
            raw_b64 = data_url.split(",", 1)[1]
        else:
            raw_b64 = data_url
        if not raw_b64:
            self._send_error_json("Missing image data_url", status=400)
            return
        src_bytes = base64.b64decode(raw_b64)
        fmt = str(body.get("format") or "png").strip().lower()
        fmt_aliases = {"jpg": "jpeg", "tif": "tiff"}
        fmt = fmt_aliases.get(fmt, fmt)
        allowed = {"png", "jpeg", "webp", "tiff", "bmp", "pdf", "svg"}
        if fmt not in allowed:
            self._send_error_json(
                f"Unsupported image format '{fmt}'. Choose one of: {sorted(allowed)}",
                status=400,
            )
            return
        quality = max(1, min(100, int(body.get("quality", 92))))
        bg_hex = str(body.get("background") or "#ffffff").strip()
        try:
            bg_rgb = ImageColor.getrgb(bg_hex)[:3]
        except Exception:
            bg_rgb = (255, 255, 255)

        img = Image.open(io.BytesIO(src_bytes)).convert("RGBA")
        if fmt == "svg":
            png_buf = io.BytesIO()
            img.save(png_buf, format="PNG")
            b64_png = base64.b64encode(png_buf.getvalue()).decode("ascii")
            w, h = img.size
            svg = (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                f'viewBox="0 0 {w} {h}">'
                f'<image href="data:image/png;base64,{b64_png}" width="{w}" height="{h}"/>'
                f"</svg>"
            )
            out_bytes = svg.encode("utf-8")
            ctype = "image/svg+xml"
            ext = "svg"
        else:
            buf = io.BytesIO()
            if fmt in ("jpeg", "bmp", "pdf"):
                flat = Image.new("RGB", img.size, bg_rgb)
                flat.paste(img, mask=img.split()[3])
                if fmt == "jpeg":
                    flat.save(buf, format="JPEG", quality=quality)
                elif fmt == "bmp":
                    flat.save(buf, format="BMP")
                else:
                    flat.save(buf, format="PDF", resolution=150.0)
            elif fmt == "webp":
                img.save(buf, format="WEBP", quality=quality)
            elif fmt == "tiff":
                img.save(buf, format="TIFF")
            else:
                img.save(buf, format="PNG")
            out_bytes = buf.getvalue()
            ctype_map = {
                "png": "image/png",
                "jpeg": "image/jpeg",
                "webp": "image/webp",
                "tiff": "image/tiff",
                "bmp": "image/bmp",
                "pdf": "application/pdf",
            }
            ctype = ctype_map[fmt]
            ext = "jpg" if fmt == "jpeg" else fmt

        filename = str(body.get("filename") or "").strip()
        if filename:
            out_path = Path(filename).expanduser()
            if not out_path.suffix:
                out_path = out_path.with_suffix(f".{ext}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(out_bytes)
            self._server().log_console(
                "export",
                f"Exported image ({ext.upper()})",
                f"Saved {len(out_bytes)} bytes to {out_path}",
            )
            self._send_json(
                {"path": str(out_path), "format": ext, "bytes": len(out_bytes)}
            )
            return

        dl_name = str(body.get("download_name") or f"baderkit_export.{ext}")
        self._send_bytes(
            out_bytes,
            status=200,
            content_type=ctype,
            extra_headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
        )

    def _handle_export_table(self, body: dict[str, Any]) -> None:
        fmt = str(body.get("format") or "csv").strip().lower()
        rows = body.get("rows") or []
        if fmt == "json":
            text = json.dumps(_json_safe(rows), indent=2)
            ctype = "application/json"
            ext = "json"
        else:
            delim = "\t" if fmt == "tsv" else ","
            buf = io.StringIO()
            if rows and isinstance(rows[0], dict):
                keys = list(rows[0].keys())
                writer = csv.DictWriter(buf, fieldnames=keys, delimiter=delim)
                writer.writeheader()
                for r in rows:
                    flat = {
                        k: (
                            json.dumps(v)
                            if isinstance(v, (list, dict))
                            else ("" if v is None else v)
                        )
                        for k, v in r.items()
                    }
                    writer.writerow(flat)
            text = buf.getvalue()
            ctype = "text/tab-separated-values" if fmt == "tsv" else "text/csv"
            ext = fmt if fmt in ("csv", "tsv") else "csv"

        filename = str(body.get("filename") or "").strip()
        if filename:
            out_path = Path(filename).expanduser()
            if not out_path.suffix:
                out_path = out_path.with_suffix(f".{ext}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            self._send_json(
                {"path": str(out_path), "format": ext, "bytes": len(text.encode())}
            )
            return
        self._send_bytes(
            text.encode("utf-8"),
            status=200,
            content_type=ctype,
            extra_headers={
                "Content-Disposition": f'attachment; filename="baderkit_table.{ext}"'
            },
        )

    def _handle_export(self, tab, body: dict[str, Any]) -> dict[str, Any]:
        fmt = str(body["format"]).lower()
        out = Path(body["filename"])
        ws = self._server().workspace
        if fmt == "json":
            if tab.analysis is not None and hasattr(tab.analysis, "write_json"):
                tab.analysis.write_json(out)
            else:
                out.write_text(
                    json.dumps(_json_safe(tab.summary), indent=2), encoding="utf-8"
                )
        elif fmt == "atom_tsv" and tab.analysis is not None:
            tab.analysis.write_atom_tsv(out)
        elif fmt == "basin_tsv" and tab.analysis is not None:
            tab.analysis.write_basin_tsv(out)
        elif fmt in ("glb", "stl", "obj"):
            grid = ws.get_grid(tab, "reference_grid")
            layer = tab.scene.surfaces[0]
            with _ANALYSIS_LOCK:
                mesh = build_isosurface(
                    grid,
                    iso_value=layer.iso_value,
                    mask=_compute_basin_mask(tab, grid),
                    smooth=layer.smooth,
                    smooth_iterations=layer.smooth_iterations,
                    cap_boundary=layer.show_caps,
                )
            if fmt == "glb":
                export_glb(mesh, out)
            elif fmt == "stl":
                export_stl(mesh, out)
            else:
                export_obj(mesh, out)
        elif fmt == "html":
            grid = ws.get_grid(tab, "reference_grid")
            layer = tab.scene.surfaces[0]
            atoms_data = build_atoms_and_bonds(
                grid.structure,
                atom_style=tab.scene.atoms,
                bond_style=tab.scene.bonds,
                bounds=tab.scene.bounds,
            )
            with _ANALYSIS_LOCK:
                mesh = build_isosurface(
                    grid, iso_value=layer.iso_value, mask=_compute_basin_mask(tab, grid)
                )
            export_webgl_html(
                atoms_data,
                out,
                surface_mesh=mesh,
                surface_color=layer.color,
                surface_opacity=layer.opacity,
                title=tab.title,
            )
        else:
            raise ValueError(f"Unsupported export format '{fmt}'")
        return {"path": str(out), "format": fmt}


def create_server(
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    max_ram_mb: float = 1536.0,
) -> BaderKitServer:
    return BaderKitServer((host, port), token=token, max_ram_mb=max_ram_mb)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    max_ram_mb: float = 1536.0,
    open_browser: bool = True,
    print_ready_json: bool = False,
) -> None:
    server = create_server(host=host, port=port, token=token, max_ram_mb=max_ram_mb)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    if print_ready_json:
        print(
            json.dumps(
                {
                    "host": host,
                    "port": actual_port,
                    "token": server.auth_token,
                    "url": url,
                }
            ),
            flush=True,
        )
    else:
        print(f"BaderKit workspace running at {url}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
