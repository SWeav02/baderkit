# -*- coding: utf-8 -*-
"""Zero-extra-dependency Materials Project REST API v2 client (stdlib urllib)."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from baderkit.toolkit.structure import Structure

from .config import get_mp_api_key

MP_API_BASE = "https://api.materialsproject.org"
_MP_ID_RE = re.compile(r"^(?:mp|mvc)-[a-z0-9]+$", re.IGNORECASE)

_SUMMARY_FIELDS = (
    "material_id,formula_pretty,chemsys,symmetry,band_gap,"
    "energy_above_hull,nsites,volume"
)

_SORT_FIELD_MAP = {
    "energy_above_hull": "energy_above_hull",
    "nsites": "nsites",
    "band_gap": "band_gap",
    "-band_gap": "-band_gap",
    "formula": "formula_pretty",
    "formula_pretty": "formula_pretty",
    "material_id": "material_id",
}


def _mp_get(
    endpoint: str,
    params: dict[str, Any],
    api_key: str | None = None,
    timeout: float = 60.0,
    retries: int = 2,
) -> dict:
    key = get_mp_api_key(api_key)
    if not key:
        raise ValueError(
            "Materials Project API key required. Pass api_key, set MP_API_KEY, "
            "or run save_mp_api_key()."
        )
    qs = urlencode({k: v for k, v in params.items() if v is not None})
    url = f"{MP_API_BASE}{endpoint}"
    if qs:
        url = f"{url}?{qs}"
    req = Request(
        url,
        headers={
            "X-API-KEY": key,
            "Accept": "application/json",
            "User-Agent": "baderkit-dft/1.0",
        },
    )
    delays = (1.0, 2.5)
    for attempt in range(max(0, int(retries)) + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delays[min(attempt, len(delays) - 1)])
                continue
            raise RuntimeError(
                f"Materials Project API error ({exc.code}): {detail}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                time.sleep(delays[min(attempt, len(delays) - 1)])
                continue
            reason = getattr(exc, "reason", str(exc))
            raise RuntimeError(
                f"Failed to contact Materials Project API: {reason}"
            ) from exc
    raise RuntimeError("Failed to contact Materials Project API")


def _normalize_summary_row(row: dict[str, Any]) -> dict[str, Any]:
    sym = row.get("symmetry") or {}
    return {
        "material_id": row.get("material_id"),
        "formula_pretty": row.get("formula_pretty"),
        "chemsys": row.get("chemsys"),
        "spacegroup": sym.get("symbol"),
        "crystal_system": sym.get("crystal_system"),
        "band_gap": row.get("band_gap"),
        "energy_above_hull": row.get("energy_above_hull"),
        "nsites": row.get("nsites"),
        "volume": row.get("volume"),
    }


def _clean_elem_list(items: list[str] | str | None) -> list[str]:
    if not items:
        return []
    if isinstance(items, str):
        raw = re.split(r"[,\s;]+", items.strip())
    else:
        raw = [str(x).strip() for x in items]
    return [tok.capitalize() for tok in raw if tok and tok.isalpha()]


def search_materials_paged(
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
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    Search Materials Project summaries with filtering and pagination.
    Uses `_per_page` and `_page` (never mixing `_limit` with `_page`).
    """
    q = (query or "").strip()
    pg = max(1, int(page))
    pp = max(1, min(int(per_page), 100))

    params: dict[str, Any] = {
        "_fields": _SUMMARY_FIELDS,
        "_per_page": pp,
        "_page": pg,
        "_sort_fields": _SORT_FIELD_MAP.get(
            (sort_by or "energy_above_hull").strip(), "energy_above_hull"
        ),
    }

    if q:
        if _MP_ID_RE.match(q):
            params["material_ids"] = q.lower()
        elif "-" in q and all(tok.isalpha() for tok in q.split("-") if tok):
            params["chemsys"] = q
        else:
            params["formula"] = q

    inc = _clean_elem_list(elements)
    if inc:
        params["elements"] = ",".join(inc)
    exc = _clean_elem_list(exclude_elements)
    if exc:
        params["exclude_elements"] = ",".join(exc)

    if energy_above_hull_max is not None:
        params["energy_above_hull_max"] = float(energy_above_hull_max)
    if band_gap_min is not None:
        params["band_gap_min"] = float(band_gap_min)
    if band_gap_max is not None:
        params["band_gap_max"] = float(band_gap_max)
    if nsites_max is not None:
        params["num_sites_max"] = int(nsites_max)
    if crystal_system and crystal_system.strip():
        params["crystal_system"] = crystal_system.strip().capitalize()

    payload = _mp_get("/materials/summary/", params, api_key=api_key)
    rows = payload.get("data") or []
    items = [_normalize_summary_row(r) for r in rows]
    meta = payload.get("meta") or {}
    total = int(
        meta.get("total_doc") if meta.get("total_doc") is not None else len(items)
    )
    pages = max(1, math.ceil(total / pp)) if total > 0 else 1
    return {
        "results": items,
        "total": total,
        "page": pg,
        "per_page": pp,
        "pages": pages,
    }


def search_materials(
    query: str,
    api_key: str | None = None,
    limit: int = 20,
    energy_above_hull_max: float | None = None,
) -> list[dict[str, Any]]:
    """
    Search Materials Project summaries by MP-ID (e.g. 'mp-149'), formula
    (e.g. 'Ca2N'), or dash-separated chemical system (e.g. 'Ca-N').
    """
    q = query.strip()
    if not q:
        return []
    res = search_materials_paged(
        query=q,
        energy_above_hull_max=energy_above_hull_max,
        page=1,
        per_page=max(1, min(int(limit), 100)),
        api_key=api_key,
    )
    return res["results"]


def fetch_structure(
    material_id: str,
    api_key: str | None = None,
) -> Structure:
    """Download a crystal structure by MP-ID and return a baderkit Structure."""
    mp_id = material_id.strip().lower()
    errors: list[str] = []

    try:
        payload = _mp_get(
            "/materials/summary/",
            {"material_ids": mp_id, "_fields": "material_id,structure"},
            api_key=api_key,
        )
        rows = payload.get("data") or []
        if rows and rows[0].get("structure"):
            return Structure.from_dict(rows[0]["structure"])
    except Exception as exc:
        errors.append(f"summary: {exc}")

    try:
        payload = _mp_get(
            "/materials/core/",
            {"material_ids": mp_id, "_fields": "material_id,structure"},
            api_key=api_key,
        )
        rows = payload.get("data") or []
        if rows and rows[0].get("structure"):
            return Structure.from_dict(rows[0]["structure"])
    except Exception as exc:
        errors.append(f"core: {exc}")

    if errors:
        raise RuntimeError(
            f"Failed to download structure for '{material_id}' ({'; '.join(errors)})"
        )
    raise LookupError(f"Structure not found for Materials Project ID '{material_id}'")
