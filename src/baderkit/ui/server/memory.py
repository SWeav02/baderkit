# -*- coding: utf-8 -*-
"""Deduplicated grid cache and LRU disk-memmap memory governor for multi-tab workspaces."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from baderkit.toolkit.grid import Grid


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    # Linux fallback via /proc/self/status
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    # POSIX fallback
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB
        return float(rss) / (
            1024.0 * 1024.0 if os.uname().sysname == "Darwin" else 1024.0
        )
    except Exception:
        return 0.0


class GridEntry:
    """Deduplicated Grid handle that can spill heavy float64 arrays to disk."""

    def __init__(self, key: str, path: str | None, grid: Grid, spill_dir: Path):
        self.key = key
        self.path = path
        self._grid: Grid | None = grid
        self._meta: dict[str, Any] = {
            "shape": [int(x) for x in grid.total.shape],
            "data_type": grid.data_type.value if grid.data_type is not None else None,
            "source_format": (
                grid.source_format.value if grid.source_format is not None else None
            ),
            "sig_figs": int(grid.sig_figs),
            "spin_system": grid.spin_system,
            "structure": grid.structure.as_dict(),
            "data_aug": grid.data_aug,
            "keys": list(grid.data.keys()),
            "min": float(grid.total.min()),
            "max": float(grid.total.max()),
        }
        self._spill_files: dict[str, Path] = {}
        self._spill_dir = spill_dir
        self.spilled: bool = False
        self.ref_count: int = 0
        self.last_used: float = time.monotonic()

    @property
    def nbytes(self) -> int:
        if self._grid is None:
            return 0
        return int(sum(arr.nbytes for arr in self._grid.data.values()))

    @property
    def meta(self) -> dict[str, Any]:
        return self._meta

    def get(self) -> Grid:
        self.last_used = time.monotonic()
        if self._grid is None:
            self.hydrate()
        assert self._grid is not None
        return self._grid

    def spill(self) -> int:
        """Write grid arrays to temp .npy files and drop in-RAM references."""
        if self.spilled or self._grid is None:
            return 0
        freed = self.nbytes
        self._spill_dir.mkdir(parents=True, exist_ok=True)
        safe_id = hashlib.sha1(self.key.encode("utf-8")).hexdigest()[:16]
        files: dict[str, Path] = {}
        for k, arr in self._grid.data.items():
            existing = self._spill_files.get(k)
            if existing is not None and existing.is_file():
                # Reuse already-persisted .npy file (O(1) re-spill; never overwrite open mmap)
                files[k] = existing
                continue
            fpath = self._spill_dir / f"{safe_id}_{k}.npy"
            tmp_path = self._spill_dir / f"{safe_id}_{k}.tmp.npy"
            np.save(tmp_path, arr, allow_pickle=False)
            tmp_path.replace(fpath)
            files[k] = fpath
        self._spill_files = files
        self._grid = None
        self.spilled = True
        return freed

    def hydrate(self) -> None:
        """Reload spilled arrays from disk (via mmap_mode='r' copy-on-write)."""
        if not self.spilled or self._grid is not None:
            return
        from baderkit.toolkit.structure import Structure

        data = {
            k: np.load(p, mmap_mode="r", allow_pickle=False)
            for k, p in self._spill_files.items()
        }
        struct = Structure.from_dict(self._meta["structure"])
        self._grid = Grid(
            structure=struct,
            data=data,
            data_aug=self._meta["data_aug"],
            data_type=self._meta["data_type"],
            source_format=self._meta["source_format"],
            sig_figs=self._meta["sig_figs"],
            spin_system=self._meta["spin_system"],
        )
        self.spilled = False

    def cleanup(self) -> None:
        for p in self._spill_files.values():
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        self._spill_files.clear()


class GridStore:
    """Content/path-deduplicated store of volumetric Grid objects across tabs."""

    def __init__(self, spill_dir: Path | None = None):
        self._lock = threading.RLock()
        self._owns_spill_dir = spill_dir is None
        self.spill_dir = spill_dir or Path(tempfile.mkdtemp(prefix="baderkit_spill_"))
        self._entries: OrderedDict[str, GridEntry] = OrderedDict()

    @staticmethod
    def key_for_path(path: str | Path, total_only: bool = True) -> str:
        p = Path(path).expanduser().resolve()
        st = p.stat()
        return f"file:{p}:{st.st_mtime_ns}:{st.st_size}:{int(total_only)}"

    def load_file(self, path: str | Path, total_only: bool = True) -> GridEntry:
        p = Path(path).expanduser().resolve()
        key = self.key_for_path(p, total_only=total_only)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.ref_count += 1
                self._entries.move_to_end(key)
                return entry
        grid = Grid.from_dynamic(p, total_only=total_only)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.ref_count += 1
                self._entries.move_to_end(key)
                return entry
            entry = GridEntry(key=key, path=str(p), grid=grid, spill_dir=self.spill_dir)
            entry.ref_count = 1
            self._entries[key] = entry
            return entry

    def register_grid(self, key: str, grid: Grid, path: str | None = None) -> GridEntry:
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                existing.ref_count += 1
                self._entries.move_to_end(key)
                return existing
            entry = GridEntry(key=key, path=path, grid=grid, spill_dir=self.spill_dir)
            entry.ref_count = 1
            self._entries[key] = entry
            return entry

    def get_entry(self, key: str) -> GridEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def retain(self, key: str) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.ref_count += 1

    def release(self, key: str) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry.ref_count = max(0, entry.ref_count - 1)
            if entry.ref_count == 0:
                entry.cleanup()
                self._entries.pop(key, None)

    def entries(self) -> list[GridEntry]:
        with self._lock:
            return list(self._entries.values())

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_bytes = sum(e.nbytes for e in self._entries.values())
            spilled_count = sum(1 for e in self._entries.values() if e.spilled)
            return {
                "grid_count": len(self._entries),
                "spilled_count": spilled_count,
                "resident_mb": round(total_bytes / (1024.0 * 1024.0), 2),
            }

    def close(self) -> None:
        with self._lock:
            for e in self._entries.values():
                e.cleanup()
            self._entries.clear()
        if self._owns_spill_dir and self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


class MemoryGovernor:
    """Enforces a soft RAM budget by spilling cold tabs and grids to disk."""

    def __init__(self, max_ram_mb: float = 1536.0):
        self.max_ram_mb = max(64.0, float(max_ram_mb))

    def enforce(
        self, workspace, active_tab_id: str | None = None, force: bool = False
    ) -> dict[str, Any]:
        """Spill LRU inactive tabs when RSS or resident grid bytes exceed budget."""
        rss_mb = get_process_rss_mb()
        grid_stats = workspace.grid_store.stats()
        should_spill = (
            force
            or rss_mb > self.max_ram_mb
            or grid_stats["resident_mb"] > self.max_ram_mb * 0.75
        )
        spilled_tabs: list[str] = []
        spilled_grids: list[str] = []
        freed_bytes = 0

        if should_spill:
            # Spill oldest inactive tabs' heavy label arrays first
            candidates = sorted(
                (t for t in workspace.list_tabs_internal() if t.id != active_tab_id),
                key=lambda t: t.last_used,
            )
            for tab in candidates:
                if not tab.spilled:
                    freed = tab.spill_heavy_arrays(workspace.grid_store.spill_dir)
                    if freed > 0:
                        freed_bytes += freed
                        spilled_tabs.append(tab.id)
                # Spill grids not referenced by the active tab
                active_keys = workspace.active_grid_keys(active_tab_id)
                for gkey in tab.grid_keys.values():
                    if gkey in active_keys:
                        continue
                    entry = workspace.grid_store.get_entry(gkey)
                    if entry is not None and not entry.spilled:
                        freed_bytes += entry.spill()
                        spilled_grids.append(gkey)
                if not force and get_process_rss_mb() < self.max_ram_mb * 0.85:
                    break

        return {
            "rss_mb": round(get_process_rss_mb(), 2),
            "budget_mb": round(self.max_ram_mb, 2),
            "freed_mb": round(freed_bytes / (1024.0 * 1024.0), 2),
            "spilled_tabs": spilled_tabs,
            "spilled_grids": len(spilled_grids),
            "grid_store": workspace.grid_store.stats(),
        }
