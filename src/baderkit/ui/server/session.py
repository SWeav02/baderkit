# -*- coding: utf-8 -*-
"""Multi-tab workspace sessions and saveable .bkit workspace archives."""

from __future__ import annotations

import json
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from baderkit.plotting.scene.state import SceneState
from baderkit.toolkit.grid import Grid

from .memory import GridStore, MemoryGovernor

_HEAVY_ARRAY_ATTRS = (
    "_maxima_basin_labels",
    "_maxima_basin_images",
    "_minima_basin_labels",
    "_minima_basin_images",
    "_atom_labels",
    "_atom_images",
    "_type_basin_labels",
    "_overlap_labels",
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if np.isnan(v) or np.isinf(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "as_dict"):
        return _json_safe(obj.as_dict())
    if hasattr(obj, "value"):
        return _json_safe(obj.value)
    return obj


@dataclass
class TabSession:
    id: str
    title: str
    kind: str = (
        "grid"  # grid | bader | badelf | elf_labeler | elf_radii | overlap | critical_points | dft
    )
    grid_keys: dict[str, str] = field(default_factory=dict)  # role -> GridStore key
    scene: SceneState = field(default_factory=SceneState)
    analysis_type: str | None = None
    analysis_params: dict[str, Any] = field(default_factory=dict)
    calc_dir: str | None = None
    structure: Any = None
    mp_id: str | None = None
    analysis: Any = None
    summary: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, Any] = field(default_factory=dict)
    spilled: bool = False
    _spilled_arrays: dict[str, Path] = field(default_factory=dict)
    _cp_cache: dict[str, Any] | None = field(default=None, repr=False)
    _voronoi_cache: list[dict[str, Any]] | None = field(default=None, repr=False)
    _manifold_cache: dict[str, Any] = field(default_factory=dict, repr=False)
    last_used: float = field(default_factory=time.monotonic)
    created_at: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def invalidate_overlay_caches(self) -> None:
        """Clear cached critical-point, Voronoi, and manifold overlay payloads."""
        self._cp_cache = None
        self._voronoi_cache = None
        self._manifold_cache.clear()

    def spill_heavy_arrays(self, spill_dir: Path) -> int:
        """Persist large label/image arrays of the analysis object to disk."""
        if self.analysis is None or self.spilled:
            return 0
        spill_dir.mkdir(parents=True, exist_ok=True)
        freed = 0
        saved: dict[str, Path] = {}
        for attr in _HEAVY_ARRAY_ATTRS:
            val = getattr(self.analysis, attr, None)
            if isinstance(val, np.ndarray) and val.nbytes >= 4096:
                fpath = spill_dir / f"tab_{self.id}_{attr}.npy"
                np.save(fpath, val, allow_pickle=False)
                freed += val.nbytes
                saved[attr] = fpath
                setattr(self.analysis, attr, None)
        if saved:
            self._spilled_arrays = saved
            self.spilled = True
        return freed

    def hydrate_heavy_arrays(self) -> None:
        """Restore spilled label/image arrays back onto the analysis object."""
        if not self.spilled or self.analysis is None:
            return
        for attr, fpath in self._spilled_arrays.items():
            if fpath.exists():
                setattr(self.analysis, attr, np.load(fpath, allow_pickle=False))
        self.spilled = False

    def cleanup_spill(self) -> None:
        for fpath in self._spilled_arrays.values():
            try:
                fpath.unlink(missing_ok=True)
            except Exception:
                pass
        self._spilled_arrays.clear()

    def to_meta_dict(self, grid_store: GridStore) -> dict[str, Any]:
        grids_meta = {}
        struct_obj = self.structure
        for role, key in self.grid_keys.items():
            entry = grid_store.get_entry(key)
            if entry is not None:
                grids_meta[role] = {
                    "name": Path(entry.path).name if entry.path else role,
                    "path": entry.path,
                    "shape": entry.meta["shape"],
                    "data_type": entry.meta["data_type"],
                    "min": entry.meta["min"],
                    "max": entry.meta["max"],
                    "spilled": entry.spilled,
                }
                if struct_obj is None and getattr(entry, "_grid", None) is not None:
                    struct_obj = getattr(entry._grid, "structure", None)
        formula = None
        nsites = None
        if struct_obj is not None:
            try:
                formula = struct_obj.composition.reduced_formula
                nsites = len(struct_obj)
            except Exception:
                pass
        return {
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "analysis_type": self.analysis_type,
            "analysis_params": self.analysis_params,
            "calc_dir": self.calc_dir,
            "mp_id": self.mp_id,
            "formula": formula,
            "nsites": nsites,
            "has_grid": bool(self.grid_keys),
            "has_structure": bool(struct_obj is not None or self.grid_keys),
            "grids": grids_meta,
            "scene": self.scene.to_dict(),
            "has_results": bool(self.summary or self.tables),
            "spilled": self.spilled,
            "created_at": self.created_at,
        }


class WorkspaceManager:
    """Thread-safe coordinator of tabs, deduplicated grids, and memory budget."""

    def __init__(self, max_ram_mb: float = 1536.0, spill_dir: Path | None = None):
        self._lock = threading.RLock()
        self.grid_store = GridStore(spill_dir=spill_dir)
        self.governor = MemoryGovernor(max_ram_mb=max_ram_mb)
        self._tabs: dict[str, TabSession] = {}
        self._order: list[str] = []
        self.active_tab_id: str | None = None
        self.console_log: list[dict[str, Any]] = []

    def append_console(
        self,
        kind: str,
        title: str,
        text: str,
        tab_id: str | None = None,
        meta: dict[str, Any] | None = None,
        tables: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": uuid.uuid4().hex[:10],
            "timestamp": time.strftime("%H:%M:%S"),
            "kind": kind,
            "title": title,
            "text": text,
            "tab_id": tab_id,
            "meta": _json_safe(meta or {}),
        }
        if tables:
            entry["tables"] = _json_safe(tables)
        if payload:
            entry["payload"] = _json_safe(payload)
        with self._lock:
            self.console_log.append(entry)
            if len(self.console_log) > 500:
                self.console_log = self.console_log[-500:]
        return entry

    def get_console(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.console_log)

    def clear_console(self) -> None:
        with self._lock:
            self.console_log.clear()

    def list_tabs_internal(self) -> list[TabSession]:
        with self._lock:
            return [self._tabs[tid] for tid in self._order if tid in self._tabs]

    def active_grid_keys(self, active_tab_id: str | None) -> set[str]:
        with self._lock:
            tab = self._tabs.get(active_tab_id) if active_tab_id else None
            return set(tab.grid_keys.values()) if tab is not None else set()

    def list_tabs(self) -> dict[str, Any]:
        with self._lock:
            active_id = self.active_tab_id
            tabs = [
                self._tabs[tid].to_meta_dict(self.grid_store)
                for tid in self._order
                if tid in self._tabs
            ]
        return {
            "active_tab_id": active_id,
            "tabs": tabs,
            "memory": self.memory_status(),
        }

    def get_tab(self, tab_id: str, hydrate: bool = True) -> TabSession:
        with self._lock:
            tab = self._tabs.get(tab_id)
            if tab is None:
                raise KeyError(f"Unknown tab id: {tab_id}")
            tab.touch()
        if hydrate and tab.spilled:
            tab.hydrate_heavy_arrays()
        return tab

    def get_grid(self, tab: TabSession, role: str = "reference_grid") -> Grid:
        key = tab.grid_keys.get(role)
        if key is None:
            for fallback in ("reference_grid", "charge_grid", "total_charge_grid"):
                if fallback in tab.grid_keys:
                    key = tab.grid_keys[fallback]
                    break
        if key is None:
            raise ValueError(f"Tab '{tab.title}' has no loaded grid for role '{role}'")
        entry = self.grid_store.get_entry(key)
        if entry is None:
            raise ValueError(f"Grid entry '{key}' is no longer available")
        return entry.get()

    def open_grid_tab(
        self,
        charge_path: str | Path,
        reference_path: str | Path | None = None,
        total_path: str | Path | None = None,
        title: str | None = None,
        total_only: bool = True,
    ) -> TabSession:
        charge_entry = self.grid_store.load_file(charge_path, total_only=total_only)
        grid_keys = {"charge_grid": charge_entry.key}
        if total_path:
            tot_entry = self.grid_store.load_file(total_path, total_only=total_only)
            grid_keys["total_charge_grid"] = tot_entry.key
        if reference_path:
            ref_entry = self.grid_store.load_file(reference_path, total_only=total_only)
            grid_keys["reference_grid"] = ref_entry.key
        else:
            grid_keys["reference_grid"] = charge_entry.key
            self.grid_store.retain(charge_entry.key)

        ref_entry = self.grid_store.get_entry(grid_keys["reference_grid"])
        vmin, vmax = ref_entry.meta["min"], ref_entry.meta["max"]
        scene = SceneState()
        scene.surfaces[0].iso_value = float(vmin + 0.25 * (vmax - vmin))

        tab_id = uuid.uuid4().hex[:10]
        tab = TabSession(
            id=tab_id,
            title=title or Path(charge_path).name,
            kind="grid",
            grid_keys=grid_keys,
            scene=scene,
            calc_dir=str(Path(charge_path).expanduser().resolve().parent),
        )
        with self._lock:
            self._tabs[tab_id] = tab
            self._order.append(tab_id)
            self.active_tab_id = tab_id
        self.governor.enforce(self, active_tab_id=tab_id)
        return tab

    def open_structure_tab(
        self,
        structure: Any,
        title: str | None = None,
        mp_id: str | None = None,
        calc_dir: str | None = None,
    ) -> TabSession:
        """Open a structure-only tab immediately in the 3D viewer (no grid yet)."""
        tab_id = uuid.uuid4().hex[:10]
        formula = None
        try:
            formula = structure.composition.reduced_formula
        except Exception:
            formula = "Structure"
        scene = SceneState()
        scene.surfaces[0].visible = False
        tab = TabSession(
            id=tab_id,
            title=title or (f"{formula} ({mp_id})" if mp_id else formula),
            kind="structure",
            grid_keys={},
            scene=scene,
            structure=structure,
            mp_id=mp_id,
            calc_dir=calc_dir,
        )
        with self._lock:
            self._tabs[tab_id] = tab
            self._order.append(tab_id)
            self.active_tab_id = tab_id
        return tab

    def attach_in_memory_grids(
        self,
        tab: TabSession,
        charge_grid: Grid,
        reference_grid: Grid | None = None,
        total_charge_grid: Grid | None = None,
        title: str | None = None,
        calc_dir: str | None = None,
    ) -> TabSession:
        """Attach newly calculated DFT grids directly to an existing structure tab."""
        c_entry = self.grid_store.register_grid(f"mem:{tab.id}:charge", charge_grid)
        grid_keys = {"charge_grid": c_entry.key}
        if total_charge_grid is not None:
            t_entry = self.grid_store.register_grid(
                f"mem:{tab.id}:total", total_charge_grid
            )
            grid_keys["total_charge_grid"] = t_entry.key
        if reference_grid is not None:
            r_entry = self.grid_store.register_grid(f"mem:{tab.id}:ref", reference_grid)
            grid_keys["reference_grid"] = r_entry.key
        else:
            grid_keys["reference_grid"] = c_entry.key
            self.grid_store.retain(c_entry.key)

        ref_entry = self.grid_store.get_entry(grid_keys["reference_grid"])
        vmin, vmax = ref_entry.meta["min"], ref_entry.meta["max"]
        tab.grid_keys = grid_keys
        tab.kind = "grid"
        tab.structure = getattr(charge_grid, "structure", tab.structure)
        tab.scene.surfaces[0].visible = True
        tab.scene.surfaces[0].iso_value = float(vmin + 0.25 * (vmax - vmin))
        if title:
            tab.title = title
        if calc_dir:
            tab.calc_dir = calc_dir
        tab.invalidate_overlay_caches()
        self.governor.enforce(self, active_tab_id=tab.id)
        return tab

    def open_in_memory_grids(
        self,
        charge_grid: Grid,
        reference_grid: Grid | None = None,
        total_charge_grid: Grid | None = None,
        title: str = "Analysis",
        analysis: Any = None,
        analysis_type: str | None = None,
        analysis_params: dict[str, Any] | None = None,
    ) -> TabSession:
        tab_id = uuid.uuid4().hex[:10]
        c_entry = self.grid_store.register_grid(f"mem:{tab_id}:charge", charge_grid)
        grid_keys = {"charge_grid": c_entry.key}
        if total_charge_grid is not None:
            t_entry = self.grid_store.register_grid(
                f"mem:{tab_id}:total", total_charge_grid
            )
            grid_keys["total_charge_grid"] = t_entry.key
        if reference_grid is not None:
            r_entry = self.grid_store.register_grid(f"mem:{tab_id}:ref", reference_grid)
            grid_keys["reference_grid"] = r_entry.key
        else:
            grid_keys["reference_grid"] = c_entry.key
            self.grid_store.retain(c_entry.key)

        ref_entry = self.grid_store.get_entry(grid_keys["reference_grid"])
        vmin, vmax = ref_entry.meta["min"], ref_entry.meta["max"]
        scene = SceneState()
        scene.surfaces[0].iso_value = float(vmin + 0.25 * (vmax - vmin))

        tab = TabSession(
            id=tab_id,
            title=title,
            kind=analysis_type or "grid",
            grid_keys=grid_keys,
            scene=scene,
            analysis=analysis,
            analysis_type=analysis_type,
            analysis_params=analysis_params or {},
        )
        if analysis is not None and analysis_type is not None:
            summary, tables = extract_analysis_payload(analysis, analysis_type)
            tab.summary = summary
            tab.tables = tables
        with self._lock:
            self._tabs[tab_id] = tab
            self._order.append(tab_id)
            self.active_tab_id = tab_id
        self.governor.enforce(self, active_tab_id=tab_id)
        return tab

    def activate_tab(self, tab_id: str) -> TabSession:
        tab = self.get_tab(tab_id, hydrate=True)
        with self._lock:
            self.active_tab_id = tab_id
        for key in tab.grid_keys.values():
            entry = self.grid_store.get_entry(key)
            if entry is not None and entry.spilled:
                entry.hydrate()
        self.governor.enforce(self, active_tab_id=tab_id)
        return tab

    def duplicate_tab(self, tab_id: str) -> TabSession:
        src = self.get_tab(tab_id, hydrate=True)
        new_id = uuid.uuid4().hex[:10]
        new_keys = dict(src.grid_keys)
        for key in new_keys.values():
            self.grid_store.retain(key)
        dup = TabSession(
            id=new_id,
            title=f"{src.title} (copy)",
            kind=src.kind,
            grid_keys=new_keys,
            scene=SceneState.from_dict(src.scene.to_dict()),
            analysis_type=src.analysis_type,
            analysis_params=dict(src.analysis_params),
            analysis=src.analysis,
            summary=dict(src.summary),
            tables=dict(src.tables),
        )
        with self._lock:
            self._tabs[new_id] = dup
            self._order.append(new_id)
            self.active_tab_id = new_id
        return dup

    def close_tab(self, tab_id: str) -> bool:
        with self._lock:
            tab = self._tabs.pop(tab_id, None)
            if tab is None:
                return False
            if tab_id in self._order:
                self._order.remove(tab_id)
            if self.active_tab_id == tab_id:
                self.active_tab_id = self._order[-1] if self._order else None
        tab.cleanup_spill()
        for key in tab.grid_keys.values():
            self.grid_store.release(key)
        return True

    def memory_status(self) -> dict[str, Any]:
        from .memory import get_process_rss_mb

        return {
            "rss_mb": round(get_process_rss_mb(), 2),
            "budget_mb": round(self.governor.max_ram_mb, 2),
            "tab_count": len(self._tabs),
            "spilled_tabs": sum(1 for t in self._tabs.values() if t.spilled),
            "grid_store": self.grid_store.stats(),
        }

    def close(self) -> None:
        with self._lock:
            for tab in self._tabs.values():
                tab.cleanup_spill()
            self._tabs.clear()
            self._order.clear()
            self.active_tab_id = None
        self.grid_store.close()


def detect_pseudopotentials_in_dir(
    directory: str | Path | None,
) -> tuple[list[str], dict[str, float] | None]:
    """
    Search `directory` (non-recursively) for pseudopotential files (POTCAR, .UPF,
    .upf, PAW .xml) and parse their valence electron counts for oxidation states.
    """
    if not directory:
        return [], None
    d = Path(directory).expanduser()
    if not d.is_dir():
        return [], None
    pp_files: list[str] = []
    for item in sorted(d.iterdir()):
        if not item.is_file():
            continue
        name = item.name
        low = name.lower()
        if low == "vasprun.xml":
            continue
        if (
            "POTCAR" in name
            or low.endswith(".upf")
            or (low.endswith(".xml") and "paw" in low)
        ):
            pp_files.append(str(item))
    if not pp_files:
        return [], None
    try:
        from baderkit.global_numba.file_parsers import load_pseudo

        vc = load_pseudo(pp_files)
        if isinstance(vc, dict) and vc:
            return pp_files, {str(k): float(v) for k, v in vc.items()}
    except Exception:
        pass
    return pp_files, None


def extract_analysis_payload(
    analysis: Any, analysis_type: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build compact JSON summaries and interactive table rows for any BaderKit analysis."""
    summary: dict[str, Any] = {}
    tables: dict[str, Any] = {}

    if analysis_type == "critical_points":
        points = []
        for kind, attr in (
            ("maxima", "maxima_frac"),
            ("saddle2", "saddle2_frac"),
            ("saddle1", "saddle1_frac"),
            ("minima", "minima_frac"),
        ):
            fracs = getattr(analysis, attr, None)
            if fracs is None:
                continue
            for idx, f in enumerate(np.asarray(fracs)):
                points.append(
                    {
                        "kind": kind,
                        "index": idx,
                        "frac": [round(float(x), 5) for x in f],
                    }
                )
        summary = {
            "total_critical_points": len(points),
            "has_morse_graph": True,
            "has_manifolds": True,
        }
        tables["critical_points"] = points
        return _json_safe(summary), _json_safe(tables)

    if hasattr(analysis, "to_dict"):
        try:
            raw = analysis.to_dict(serializable=True)
        except TypeError:
            raw = analysis.to_dict()
    else:
        raw = {}
    summary = _json_safe(raw)
    summary["has_morse_graph"] = bool(
        getattr(analysis, "morse_graph", None) is not None
    )
    summary["has_manifolds"] = bool(
        analysis_type == "bader"
        or hasattr(analysis, "maxima_basin_labels")
        or hasattr(analysis, "bader")
    )

    # Atom table (Bader, Badelf, ElfRadii, Overlap) with optional oxidation states
    struct = getattr(analysis, "nna_structure", None) or getattr(
        analysis, "structure", None
    )
    charges = getattr(analysis, "atom_charges", None)
    volumes = getattr(analysis, "atom_volumes", None)
    oxis = None
    vc = getattr(analysis, "valence_counts", None)
    if isinstance(vc, dict) and vc and hasattr(analysis, "oxidation_states"):
        try:
            oxis = analysis.oxidation_states
        except Exception:
            oxis = None
    if struct is not None and charges is not None:
        atom_rows = []
        for i, site in enumerate(struct):
            row = {
                "index": i,
                "label": getattr(site, "label", f"{site.specie.symbol}{i}"),
                "species": site.specie.symbol,
                "charge": float(charges[i]) if i < len(charges) else None,
                "volume": (
                    float(volumes[i])
                    if volumes is not None and i < len(volumes)
                    else None
                ),
            }
            if oxis is not None and i < len(oxis):
                row["oxidation_state"] = float(oxis[i])
            row["frac"] = [round(float(x), 4) for x in site.frac_coords]
            atom_rows.append(row)
        tables["atoms"] = _json_safe(atom_rows)

        tot_e = getattr(analysis, "total_electron_number", None)
        if tot_e is not None:
            summary["total_charge"] = _json_safe(tot_e)
        else:
            summary["total_charge"] = float(
                sum(float(c) for c in charges if c is not None)
            )
        vac_q = getattr(analysis, "vacuum_charge", None)
        if vac_q is not None:
            summary["vacuum_charge"] = _json_safe(vac_q)
        summary["has_oxidation_states"] = oxis is not None
        if isinstance(vc, dict) and vc:
            summary["valence_counts"] = _json_safe(vc)

    # Basin / feature table (support Bader, ElfLabeler, and Badelf uniformly)
    lbl_obj = getattr(analysis, "labeler", None)
    if analysis_type in ("bader", "elf_labeler", "badelf"):
        b_src = (
            analysis
            if getattr(analysis, "basin_charges", None) is not None
            else lbl_obj
        )
        b_charges = getattr(b_src, "basin_charges", None) if b_src is not None else None
        b_vols = getattr(b_src, "basin_volumes", None) if b_src is not None else None
        b_fracs = getattr(b_src, "maxima_frac", None) if b_src is not None else None
        if b_charges is not None:
            tables["basins"] = _json_safe(
                [
                    {
                        "index": i,
                        "charge": float(b_charges[i]),
                        "volume": float(b_vols[i]) if b_vols is not None else None,
                        "frac": (
                            [round(float(x), 4) for x in b_fracs[i]]
                            if b_fracs is not None and i < len(b_fracs)
                            else None
                        ),
                    }
                    for i in range(len(b_charges))
                ]
            )
    if analysis_type in ("elf_labeler", "badelf"):
        f_src = lbl_obj if lbl_obj is not None else analysis
        features = getattr(f_src, "types_in_system", None)
        if features is not None:
            tables["features"] = [
                {"index": i, "label": str(f)} for i, f in enumerate(features)
            ]
    if analysis_type == "overlap":
        pol = getattr(analysis, "polarization_indexes", None)
        atomicity = getattr(analysis, "atomicities", None)
        depths = getattr(analysis, "attractor_depths", None)
        if pol is not None:
            tables["overlaps"] = _json_safe(
                [
                    {
                        "index": i,
                        "polarization_index": float(pol[i]),
                        "atomicity": (
                            int(atomicity[i])
                            if atomicity is not None and i < len(atomicity)
                            else None
                        ),
                        "attractor_depth": (
                            float(depths[i])
                            if depths is not None and i < len(depths)
                            else None
                        ),
                    }
                    for i in range(len(pol))
                ]
            )
    elif analysis_type == "elf_radii":
        a_radii = getattr(analysis, "atom_radii", None)
        a_types = getattr(analysis, "atom_bond_types", None)
        st_r = getattr(analysis, "structure", None)
        if st_r is not None and a_radii is not None:
            atom_rows = []
            for i, site in enumerate(st_r):
                atom_rows.append(
                    {
                        "index": i,
                        "label": getattr(site, "label", f"{site.specie.symbol}{i}"),
                        "species": site.specie.symbol,
                        "radius_ang": float(a_radii[i]) if i < len(a_radii) else None,
                        "bond_type": (
                            str(a_types[i])
                            if a_types is not None and i < len(a_types)
                            else None
                        ),
                        "frac": [round(float(x), 4) for x in site.frac_coords],
                    }
                )
            tables["atom_radii"] = _json_safe(atom_rows)
            summary["n_atoms"] = len(atom_rows)
            valid_r = [float(x) for x in a_radii if x is not None and np.isfinite(x)]
            if valid_r:
                summary["mean_atom_radius"] = round(sum(valid_r) / len(valid_r), 4)

        all_r = getattr(analysis, "all_radii", None)
        all_t = getattr(analysis, "all_bond_types", None)
        s_idx = getattr(analysis, "site_indices", None)
        n_idx = getattr(analysis, "neigh_indices", None)
        n_img = getattr(analysis, "neighbor_images", None)
        if all_r is not None and s_idx is not None and n_idx is not None:
            bond_rows = []
            for i in range(len(all_r)):
                si = int(s_idx[i])
                ni = int(n_idx[i])
                img_v = (
                    [int(x) for x in n_img[i]]
                    if n_img is not None and i < len(n_img)
                    else [0, 0, 0]
                )
                bond_rows.append(
                    {
                        "site": si,
                        "neighbor": ni,
                        "site_species": (
                            st_r[si].specie.symbol
                            if st_r is not None and si < len(st_r)
                            else "?"
                        ),
                        "neigh_species": (
                            st_r[ni].specie.symbol
                            if st_r is not None and ni < len(st_r)
                            else "?"
                        ),
                        "radius_ang": float(all_r[i]),
                        "bond_type": (
                            str(all_t[i])
                            if all_t is not None and i < len(all_t)
                            else None
                        ),
                        "image": img_v,
                    }
                )
            tables["bond_radii"] = _json_safe(bond_rows)
            summary["n_bonds"] = len(bond_rows)

    return summary, tables


def save_workspace_bkit(
    workspace: WorkspaceManager,
    filename: str | Path,
    embed_grids: bool = False,
) -> Path:
    """Save multi-tab workspace state (and optionally grids) to a .bkit ZIP archive."""
    path = Path(filename)
    if path.suffix.lower() != ".bkit":
        path = path.with_suffix(".bkit")

    manifest: dict[str, Any] = {
        "version": 2,
        "active_tab_id": workspace.active_tab_id,
        "budget_mb": workspace.governor.max_ram_mb,
        "tabs": [],
        "embedded_grids": {},
        "console_log": _json_safe(workspace.get_console()),
    }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tab in workspace.list_tabs_internal():
            grid_refs: dict[str, dict[str, Any]] = {}
            for role, key in tab.grid_keys.items():
                entry = workspace.grid_store.get_entry(key)
                if entry is None:
                    continue
                ref: dict[str, Any] = {"path": entry.path, "key": key}
                if embed_grids and key not in manifest["embedded_grids"]:
                    arc_name = f"grids/{len(manifest['embedded_grids'])}.json"
                    grid_dict = _json_safe(entry.get().as_dict())
                    zf.writestr(arc_name, json.dumps(grid_dict))
                    manifest["embedded_grids"][key] = arc_name
                grid_refs[role] = ref

            manifest["tabs"].append(
                {
                    "id": tab.id,
                    "title": tab.title,
                    "kind": tab.kind,
                    "analysis_type": tab.analysis_type,
                    "analysis_params": _json_safe(tab.analysis_params),
                    "calc_dir": tab.calc_dir,
                    "grid_refs": grid_refs,
                    "scene": _json_safe(tab.scene.to_dict()),
                    "summary": _json_safe(tab.summary),
                    "tables": _json_safe(tab.tables),
                }
            )
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    return path


def load_workspace_bkit(
    workspace: WorkspaceManager, filename: str | Path
) -> dict[str, Any]:
    """Restore tabs, scenes, and cached summaries from a .bkit workspace archive."""
    path = Path(filename)
    restored_ids: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        embedded = manifest.get("embedded_grids") or {}
        key_remap: dict[str, str] = {}

        for old_key, arc_name in embedded.items():
            gdict = json.loads(zf.read(arc_name).decode("utf-8"))
            grid = Grid.from_dict(gdict)
            entry = workspace.grid_store.register_grid(
                f"bkit:{uuid.uuid4().hex[:8]}", grid
            )
            key_remap[old_key] = entry.key

        for tdata in manifest.get("tabs") or []:
            grid_keys: dict[str, str] = {}
            for role, ref in (tdata.get("grid_refs") or {}).items():
                old_key = ref.get("key")
                gpath = ref.get("path")
                if old_key in key_remap:
                    grid_keys[role] = key_remap[old_key]
                    workspace.grid_store.retain(key_remap[old_key])
                elif gpath and Path(gpath).exists():
                    entry = workspace.grid_store.load_file(gpath)
                    grid_keys[role] = entry.key

            if not grid_keys:
                continue
            tab_id = uuid.uuid4().hex[:10]
            tab = TabSession(
                id=tab_id,
                title=tdata.get("title", "Restored Tab"),
                kind=tdata.get("kind", "grid"),
                grid_keys=grid_keys,
                scene=SceneState.from_dict(tdata.get("scene") or {}),
                analysis_type=tdata.get("analysis_type"),
                analysis_params=tdata.get("analysis_params") or {},
                calc_dir=tdata.get("calc_dir"),
                summary=tdata.get("summary") or {},
                tables=tdata.get("tables") or {},
            )
            with workspace._lock:
                workspace._tabs[tab_id] = tab
                workspace._order.append(tab_id)
                workspace.active_tab_id = tab_id
            restored_ids.append(tab_id)

        saved_console = manifest.get("console_log")
        if isinstance(saved_console, list):
            with workspace._lock:
                workspace.console_log = list(saved_console)

    return {
        "restored_tabs": restored_ids,
        "workspace": workspace.list_tabs(),
        "console_log": workspace.get_console(),
    }


def format_analysis_console(
    analysis_type: str,
    tables: dict[str, Any],
    summary: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> str:
    """Format analysis results into clean aligned monospace text for the Console tab."""
    lines = [f"=== {analysis_type.upper()} ==="]
    if params:
        p_str = ", ".join(f"{k}={v}" for k, v in params.items())
        lines.append(f"Parameters: {p_str}")

    atoms = tables.get("atoms") or []
    if atoms:
        has_ox = any(r.get("oxidation_state") is not None for r in atoms)
        lines.append("")
        if has_ox:
            lines.append(
                f"{'#':>3}  {'Label':<8} {'Charge':>10} {'Oxidation':>10} {'Volume':>10}   Fractional Coords"
            )
            lines.append("-" * 74)
        else:
            lines.append(
                f"{'#':>3}  {'Label':<8} {'Charge':>10} {'Volume':>10}   Fractional Coords"
            )
            lines.append("-" * 62)
        for r in atoms:
            q = f"{r['charge']:10.4f}" if r.get("charge") is not None else f"{'--':>10}"
            v = f"{r['volume']:10.4f}" if r.get("volume") is not None else f"{'--':>10}"
            fr = r.get("frac") or []
            f_str = "(" + ", ".join(f"{x:.4f}" for x in fr) + ")" if fr else ""
            if has_ox:
                ox = (
                    f"{r['oxidation_state']:+10.4f}"
                    if r.get("oxidation_state") is not None
                    else f"{'--':>10}"
                )
                lines.append(
                    f"{r['index']:>3}  {str(r.get('label', '')):<8} {q} {ox} {v}   {f_str}"
                )
            else:
                lines.append(
                    f"{r['index']:>3}  {str(r.get('label', '')):<8} {q} {v}   {f_str}"
                )
        tot_q = sum(r["charge"] for r in atoms if r.get("charge") is not None)
        tot_v = sum(r["volume"] for r in atoms if r.get("volume") is not None)
        if has_ox:
            tot_ox = sum(
                r["oxidation_state"]
                for r in atoms
                if r.get("oxidation_state") is not None
            )
            lines.append("-" * 74)
            lines.append(f"{'Sum':<13} {tot_q:10.4f} {tot_ox:+10.4f} {tot_v:10.4f}")
        else:
            lines.append("-" * 62)
            lines.append(f"{'Sum':<13} {tot_q:10.4f} {tot_v:10.4f}")
        if summary and summary.get("total_charge") is not None:
            lines.append(f"Total charge: {float(summary['total_charge']):.6f} e-")

    basins = tables.get("basins") or []
    if basins:
        lines.append("")
        lines.append(f"Basins ({len(basins)} total):")
        lines.append(f"{'#':>3}  {'Charge':>10} {'Volume':>10}   Fractional Coords")
        lines.append("-" * 52)
        for r in basins[:40]:
            q = f"{r['charge']:10.4f}" if r.get("charge") is not None else f"{'--':>10}"
            v = f"{r['volume']:10.4f}" if r.get("volume") is not None else f"{'--':>10}"
            fr = r.get("frac") or []
            f_str = "(" + ", ".join(f"{x:.4f}" for x in fr) + ")" if fr else ""
            lines.append(f"{r['index']:>3}  {q} {v}   {f_str}")
        if len(basins) > 40:
            lines.append(f"  ... ({len(basins) - 40} more basins)")

    features = tables.get("features") or []
    if features:
        lines.append("")
        lines.append("Chemical features: " + ", ".join(f["label"] for f in features))

    overlaps = tables.get("overlaps") or []
    if overlaps:
        lines.append("")
        lines.append(f"{'#':>3}  {'Polariz.':>10} {'Atomicity':>10} {'Depth':>10}")
        lines.append("-" * 38)
        for r in overlaps[:40]:
            pol = (
                f"{r['polarization_index']:10.4f}"
                if r.get("polarization_index") is not None
                else f"{'--':>10}"
            )
            at = (
                f"{r['atomicity']:>10}"
                if r.get("atomicity") is not None
                else f"{'--':>10}"
            )
            dp = (
                f"{r['attractor_depth']:10.5f}"
                if r.get("attractor_depth") is not None
                else f"{'--':>10}"
            )
            lines.append(f"{r['index']:>3}  {pol} {at} {dp}")

    cps = tables.get("critical_points") or []
    if cps:
        counts: dict[str, int] = {}
        for p in cps:
            counts[p["kind"]] = counts.get(p["kind"], 0) + 1
        lines.append("")
        lines.append(
            "Critical points: "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )

    atom_radii = tables.get("atom_radii") or []
    if atom_radii:
        lines.append("")
        lines.append(f"Atom Radii ({len(atom_radii)} sites):")
        lines.append(f"{'#':>3}  {'Label':<8} {'Radius (Å)':>11}  {'Bond Type'}")
        lines.append("-" * 44)
        for r in atom_radii:
            rad = (
                f"{r['radius_ang']:11.4f}"
                if r.get("radius_ang") is not None
                else f"{'--':>11}"
            )
            lines.append(
                f"{r['index']:>3}  {str(r.get('label', '')):<8} {rad}  {r.get('bond_type') or '—'}"
            )
    bond_radii = tables.get("bond_radii") or []
    if bond_radii:
        lines.append("")
        lines.append(f"Bond Radii ({len(bond_radii)} bonds):")
        lines.append(
            f"{'Site':<8} {'Neigh':<8} {'Radius (Å)':>11}  {'Bond Type':<12} {'Image'}"
        )
        lines.append("-" * 58)
        for r in bond_radii[:60]:
            s_lbl = f"{r.get('site_species', '?')}{r.get('site', 0)}"
            n_lbl = f"{r.get('neigh_species', '?')}{r.get('neighbor', 0)}"
            rad = (
                f"{r['radius_ang']:11.4f}"
                if r.get("radius_ang") is not None
                else f"{'--':>11}"
            )
            lines.append(
                f"{s_lbl:<8} {n_lbl:<8} {rad}  {str(r.get('bond_type') or '—'):<12} {r.get('image')}"
            )
        if len(bond_radii) > 60:
            lines.append(f"  ... ({len(bond_radii) - 60} more bonds)")

    return "\n".join(lines)
