# -*- coding: utf-8 -*-
"""Lightweight offline SQLite index of Materials Project summary metadata."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from .config import get_baderkit_home
from .mp_client import _clean_elem_list, _mp_get, search_materials_paged

_MP_ID_RE = re.compile(r"^(?:mp|mvc)-[a-z0-9]+$", re.IGNORECASE)
_INDEX_FIELDS = (
    "material_id,formula_pretty,chemsys,symmetry,band_gap,"
    "energy_above_hull,nsites,volume,last_updated"
)

_LOCAL_SORT_MAP = {
    "energy_above_hull": "COALESCE(energy_above_hull, 999.0) ASC, nsites ASC",
    "nsites": "COALESCE(nsites, 999999) ASC, COALESCE(energy_above_hull, 999.0) ASC",
    "band_gap": "COALESCE(band_gap, 999.0) ASC, COALESCE(energy_above_hull, 999.0) ASC",
    "-band_gap": "COALESCE(band_gap, -1.0) DESC, COALESCE(energy_above_hull, 999.0) ASC",
    "formula": "formula_pretty ASC, COALESCE(energy_above_hull, 999.0) ASC",
    "formula_pretty": "formula_pretty ASC, COALESCE(energy_above_hull, 999.0) ASC",
    "material_id": "material_id ASC",
}


def get_mp_index_path() -> Path:
    """Return the path to the local offline Materials Project SQLite index."""
    return get_baderkit_home() / "mp_index.sqlite"


def _connect(path: Path | None = None) -> sqlite3.Connection:
    db_path = Path(path) if path is not None else get_mp_index_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS materials (
            material_id TEXT PRIMARY KEY,
            formula_pretty TEXT,
            chemsys TEXT,
            spacegroup TEXT,
            crystal_system TEXT,
            band_gap REAL,
            energy_above_hull REAL,
            nsites INTEGER,
            volume REAL,
            last_updated TEXT
        )
        """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_materials_formula ON materials(formula_pretty)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_materials_chemsys ON materials(chemsys)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_materials_ehull ON materials(energy_above_hull)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_materials_bg ON materials(band_gap)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """)
    return conn


def _normalize_chemsys(raw: str) -> str:
    parts = [p.strip().capitalize() for p in raw.split("-") if p.strip()]
    return "-".join(sorted(set(parts)))


def _derive_chemsys_from_row(row: dict[str, Any]) -> str:
    cs = row.get("chemsys")
    if cs:
        return _normalize_chemsys(str(cs))
    formula = str(row.get("formula_pretty") or "")
    elems = re.findall(r"[A-Z][a-z]?", formula)
    if elems:
        return "-".join(sorted(set(elems)))
    return ""


def get_index_status(path: Path | None = None) -> dict[str, Any]:
    """Return count, file size, last build time, and API metadata of the local index."""
    db_path = Path(path) if path is not None else get_mp_index_path()
    if not db_path.exists():
        return {
            "exists": False,
            "path": str(db_path),
            "count": 0,
            "size_mb": 0.0,
            "built_at": None,
            "last_updated": None,
            "remote_total": None,
            "api_version": None,
        }
    conn = _connect(db_path)
    try:
        count = int(conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0])
        meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    finally:
        conn.close()
    try:
        size_mb = round(db_path.stat().st_size / (1024 * 1024), 2)
    except OSError:
        size_mb = 0.0
    remote_total = meta_rows.get("remote_total")
    return {
        "exists": True,
        "path": str(db_path),
        "count": count,
        "size_mb": size_mb,
        "built_at": meta_rows.get("built_at"),
        "last_updated": meta_rows.get("last_updated"),
        "remote_total": (
            int(remote_total) if remote_total and remote_total.isdigit() else None
        ),
        "api_version": meta_rows.get("api_version"),
    }


def upsert_materials(rows: list[dict[str, Any]], path: Path | None = None) -> int:
    """Insert or update MP summary rows in the local SQLite index."""
    if not rows:
        return 0
    conn = _connect(path)
    prepared = []
    max_updated: str | None = None
    for row in rows:
        mid = str(row.get("material_id") or "").strip().lower()
        if not mid:
            continue
        sym = row.get("symmetry") or {}
        sg = (
            row.get("spacegroup")
            if isinstance(row.get("spacegroup"), str)
            else sym.get("symbol")
        )
        csys = (
            row.get("crystal_system")
            if isinstance(row.get("crystal_system"), str)
            else sym.get("crystal_system")
        )
        lu = row.get("last_updated")
        lu_str = str(lu) if lu is not None else None
        if lu_str and (max_updated is None or lu_str > max_updated):
            max_updated = lu_str
        prepared.append(
            (
                mid,
                row.get("formula_pretty"),
                _derive_chemsys_from_row(row),
                sg,
                csys,
                row.get("band_gap"),
                row.get("energy_above_hull"),
                row.get("nsites"),
                row.get("volume"),
                lu_str,
            )
        )
    try:
        conn.executemany(
            """
            INSERT INTO materials (
                material_id, formula_pretty, chemsys, spacegroup, crystal_system,
                band_gap, energy_above_hull, nsites, volume, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(material_id) DO UPDATE SET
                formula_pretty=excluded.formula_pretty,
                chemsys=excluded.chemsys,
                spacegroup=excluded.spacegroup,
                crystal_system=excluded.crystal_system,
                band_gap=excluded.band_gap,
                energy_above_hull=excluded.energy_above_hull,
                nsites=excluded.nsites,
                volume=excluded.volume,
                last_updated=excluded.last_updated
            """,
            prepared,
        )
        if max_updated:
            prev = conn.execute(
                "SELECT value FROM meta WHERE key='last_updated'"
            ).fetchone()
            if prev is None or max_updated > str(prev[0]):
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('last_updated', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (max_updated,),
                )
        conn.commit()
    finally:
        conn.close()
    return len(prepared)


def search_local_index_paged(
    query: str = "",
    elements: list[str] | str | None = None,
    exclude_elements: list[str] | str | None = None,
    energy_above_hull_max: float | None = None,
    band_gap_min: float | None = None,
    band_gap_max: float | None = None,
    nsites_max: int | None = None,
    crystal_system: str | None = None,
    sort_by: str = "energy_above_hull",
    page: int = 1,
    per_page: int = 20,
    path: Path | None = None,
) -> dict[str, Any]:
    """Query the offline SQLite MP index with filtering, sorting, and exact pagination."""
    pg = max(1, int(page))
    pp = max(1, min(int(per_page), 200))
    db_path = Path(path) if path is not None else get_mp_index_path()
    if not db_path.exists():
        return {"results": [], "total": 0, "page": pg, "per_page": pp, "pages": 1}

    q = (query or "").strip()
    where_clauses: list[str] = ["1=1"]
    params: list[Any] = []

    if q:
        if _MP_ID_RE.match(q):
            where_clauses.append("material_id = ?")
            params.append(q.lower())
        elif "-" in q and all(tok.isalpha() for tok in q.split("-") if tok):
            norm_cs = _normalize_chemsys(q)
            where_clauses.append("chemsys = ?")
            params.append(norm_cs)
        else:
            where_clauses.append(
                "(LOWER(formula_pretty) = LOWER(?) OR LOWER(formula_pretty) LIKE LOWER(?) "
                "OR LOWER(material_id) LIKE LOWER(?))"
            )
            params.extend([q, f"%{q}%", f"%{q}%"])

    for el in _clean_elem_list(elements):
        where_clauses.append("('-' || COALESCE(chemsys, '') || '-') LIKE ?")
        params.append(f"%-{el}-%")
    for el in _clean_elem_list(exclude_elements):
        where_clauses.append("('-' || COALESCE(chemsys, '') || '-') NOT LIKE ?")
        params.append(f"%-{el}-%")

    if energy_above_hull_max is not None:
        where_clauses.append("energy_above_hull <= ?")
        params.append(float(energy_above_hull_max))
    if band_gap_min is not None:
        where_clauses.append("band_gap >= ?")
        params.append(float(band_gap_min))
    if band_gap_max is not None:
        where_clauses.append("band_gap <= ?")
        params.append(float(band_gap_max))
    if nsites_max is not None:
        where_clauses.append("nsites <= ?")
        params.append(int(nsites_max))
    if crystal_system and crystal_system.strip():
        where_clauses.append("LOWER(crystal_system) = LOWER(?)")
        params.append(crystal_system.strip())

    where_sql = " AND ".join(where_clauses)
    order_tail = _LOCAL_SORT_MAP.get(
        (sort_by or "energy_above_hull").strip(), _LOCAL_SORT_MAP["energy_above_hull"]
    )
    if q:
        order_sql = f"CASE WHEN LOWER(formula_pretty) = LOWER(?) THEN 0 ELSE 1 END, {order_tail}"
        order_params: list[Any] = [q]
    else:
        order_sql = order_tail
        order_params = []

    offset = (pg - 1) * pp
    conn = _connect(db_path)
    try:
        total = int(
            conn.execute(
                f"SELECT COUNT(*) FROM materials WHERE {where_sql}", params
            ).fetchone()[0]
        )
        sql = (
            "SELECT material_id, formula_pretty, chemsys, spacegroup, crystal_system, "
            f"band_gap, energy_above_hull, nsites, volume FROM materials WHERE {where_sql} "
            f"ORDER BY {order_sql} LIMIT ? OFFSET ?"
        )
        rows = conn.execute(sql, [*params, *order_params, pp, offset]).fetchall()
    finally:
        conn.close()

    pages = max(1, math.ceil(total / pp)) if total > 0 else 1
    return {
        "results": [dict(r) for r in rows],
        "total": total,
        "page": pg,
        "per_page": pp,
        "pages": pages,
    }


def search_local_index(
    query: str,
    limit: int = 20,
    energy_above_hull_max: float | None = None,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query the offline SQLite MP index by MP-ID, formula, chemsys, or substring."""
    q = (query or "").strip()
    if not q:
        return []
    return search_local_index_paged(
        query=q,
        energy_above_hull_max=energy_above_hull_max,
        page=1,
        per_page=max(1, min(int(limit), 200)),
        path=path,
    )["results"]


def check_index_updates(
    api_key: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Check the remote Materials Project API for new entries or API version changes."""
    status = get_index_status(path)
    # Do NOT pass _sort_fields=-last_updated; MP API rejects sorting on last_updated (HTTP 400).
    payload = _mp_get(
        "/materials/summary/",
        {
            "_fields": "material_id",
            "_per_page": 1,
            "_page": 1,
        },
        api_key=api_key,
    )
    meta = payload.get("meta") or {}
    remote_total = meta.get("total_doc")
    remote_api_version = meta.get("api_version")
    local_count = int(status.get("count") or 0)
    local_api_version = status.get("api_version")

    update_available = False
    if local_count == 0:
        update_available = True
    elif remote_total is not None and int(remote_total) > local_count:
        update_available = True
    elif (
        remote_api_version
        and local_api_version
        and str(remote_api_version) != str(local_api_version)
    ):
        update_available = True

    return {
        "local": status,
        "remote_total": int(remote_total) if remote_total is not None else None,
        "remote_api_version": remote_api_version,
        "update_available": update_available,
    }


def _fetch_page_with_retry(
    page_num: int,
    per_page: int,
    api_key: str | None,
    cancel_event: threading.Event | None,
) -> dict[str, Any]:
    delays = (0.8, 1.8, 3.5)
    last_exc: Exception | None = None
    for attempt in range(len(delays) + 1):
        if cancel_event is not None and cancel_event.is_set():
            return {}
        try:
            return _mp_get(
                "/materials/summary/",
                {
                    "_fields": _INDEX_FIELDS,
                    "_per_page": per_page,
                    "_page": page_num,
                    "_sort_fields": "material_id",
                },
                api_key=api_key,
                retries=0,
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            transient = any(
                code in msg
                for code in ("429", "500", "502", "503", "504", "timed out", "timeout")
            )
            if not transient or attempt >= len(delays):
                raise
            time.sleep(delays[attempt])
    if last_exc is not None:
        raise last_exc
    return {}


def build_mp_index(
    api_key: str | None = None,
    max_entries: int = 0,
    page_size: int = 1000,
    workers: int = 6,
    path: Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """
    Download paginated Materials Project summary metadata into the local SQLite index
    using bounded parallel page fetches (writes serialized on the coordinator thread).
    Pass `max_entries=0` (default) to index the full Materials Project catalog.
    Always uses `_per_page` + `_page` (never mixing `_limit` with `_page`).
    """
    per_page = max(1, min(int(page_size), 1000))
    n_workers = max(1, min(int(workers), 10))
    cap = int(max_entries) if max_entries and int(max_entries) > 0 else None
    indexed = 0
    remote_total: int | None = None
    remote_api_version: str | None = None

    if cancel_event is None or not cancel_event.is_set():
        first_payload = _fetch_page_with_retry(1, per_page, api_key, cancel_event)
        meta = first_payload.get("meta") or {}
        if meta.get("total_doc") is not None:
            remote_total = int(meta["total_doc"])
        if meta.get("api_version"):
            remote_api_version = str(meta["api_version"])
        first_rows = first_payload.get("data") or []
        if first_rows:
            if cap is not None and len(first_rows) > cap:
                first_rows = first_rows[:cap]
            indexed += upsert_materials(first_rows, path=path)
            target_total = (
                min(remote_total, cap)
                if (remote_total and cap is not None)
                else (remote_total or cap or indexed)
            )
            if progress_cb is not None:
                frac = min(0.99, indexed / max(1, target_total))
                progress_cb(
                    frac,
                    f"Indexed {indexed:,}"
                    + (f" / {target_total:,}" if remote_total else "")
                    + f" Materials Project entries ({n_workers} workers)...",
                )

            if len(first_rows) == per_page and (cap is None or indexed < cap):
                total_docs = (
                    min(remote_total, cap)
                    if (remote_total is not None and cap is not None)
                    else (remote_total if remote_total is not None else cap)
                )
                if total_docs is not None:
                    last_page = max(1, math.ceil(total_docs / per_page))
                else:
                    last_page = 1
                remaining = list(range(2, last_page + 1))

                if remaining:
                    chunk_size = n_workers * 3
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        for i in range(0, len(remaining), chunk_size):
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            if cap is not None and indexed >= cap:
                                break
                            chunk = remaining[i : i + chunk_size]
                            futures = {
                                pool.submit(
                                    _fetch_page_with_retry,
                                    pg,
                                    per_page,
                                    api_key,
                                    cancel_event,
                                ): pg
                                for pg in chunk
                            }
                            for fut in as_completed(futures):
                                if cancel_event is not None and cancel_event.is_set():
                                    break
                                payload = fut.result()
                                rows = payload.get("data") or []
                                if not rows:
                                    continue
                                if cap is not None and indexed + len(rows) > cap:
                                    rows = rows[: cap - indexed]
                                if rows:
                                    indexed += upsert_materials(rows, path=path)
                                if progress_cb is not None:
                                    frac = min(0.99, indexed / max(1, target_total))
                                    progress_cb(
                                        frac,
                                        f"Indexed {indexed:,}"
                                        + (
                                            f" / {target_total:,}"
                                            if remote_total
                                            else ""
                                        )
                                        + f" Materials Project entries ({n_workers} workers)...",
                                    )

    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('built_at', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (time.strftime("%Y-%m-%d %H:%M:%S"),),
        )
        if remote_total is not None:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('remote_total', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(remote_total),),
            )
        if remote_api_version is not None:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('api_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (remote_api_version,),
            )
        conn.commit()
    finally:
        conn.close()

    status = get_index_status(path)
    if progress_cb is not None:
        progress_cb(1.0, f"Offline MP index ready ({status['count']:,} entries).")
    return status


def search_materials_fast(
    query: str = "",
    api_key: str | None = None,
    limit: int | None = None,
    elements: list[str] | str | None = None,
    exclude_elements: list[str] | str | None = None,
    energy_above_hull_max: float | None = None,
    band_gap_min: float | None = None,
    band_gap_max: float | None = None,
    nsites_max: int | None = None,
    crystal_system: str | None = None,
    sort_by: str = "energy_above_hull",
    page: int = 1,
    per_page: int = 20,
    force_live: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """
    Search the local offline MP index first with filtering and pagination,
    falling back to the live Materials Project REST API if the index is empty
    or returns zero matches on an unfiltered query.
    """
    pp = max(1, min(int(limit if limit is not None else per_page), 100))
    pg = max(1, int(page))

    has_filters = any(
        [
            elements,
            exclude_elements,
            energy_above_hull_max is not None,
            band_gap_min is not None,
            band_gap_max is not None,
            nsites_max is not None,
            crystal_system,
        ]
    )

    if not force_live:
        db_path = Path(path) if path is not None else get_mp_index_path()
        if db_path.is_file():
            local = search_local_index_paged(
                query=query,
                elements=elements,
                exclude_elements=exclude_elements,
                energy_above_hull_max=energy_above_hull_max,
                band_gap_min=band_gap_min,
                band_gap_max=band_gap_max,
                nsites_max=nsites_max,
                crystal_system=crystal_system,
                sort_by=sort_by,
                page=pg,
                per_page=pp,
                path=db_path,
            )
            if local["total"] > 0 or (has_filters and db_path.stat().st_size > 0):
                return {**local, "source": "offline"}

    live = search_materials_paged(
        query=query,
        elements=elements,
        exclude_elements=exclude_elements,
        energy_above_hull_max=energy_above_hull_max,
        band_gap_min=band_gap_min,
        band_gap_max=band_gap_max,
        nsites_max=nsites_max,
        crystal_system=crystal_system,
        sort_by=sort_by,
        page=pg,
        per_page=pp,
        api_key=api_key,
    )
    if live["results"]:
        try:
            upsert_materials(live["results"], path=path)
        except Exception:
            pass
    return {**live, "source": "live"}
