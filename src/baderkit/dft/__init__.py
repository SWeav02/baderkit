# -*- coding: utf-8 -*-
"""Optional Materials Project + Quantum ESPRESSO / GPAW automation for BaderKit."""

from .config import get_baderkit_home, load_config, save_mp_api_key
from .installer import get_engine_status, install_engine
from .mp_client import fetch_structure, search_materials, search_materials_paged
from .mp_index import (
    build_mp_index,
    check_index_updates,
    get_index_status,
    get_mp_index_path,
    search_local_index,
    search_local_index_paged,
    search_materials_fast,
)
from .pipeline import (
    AutomatedAnalysisResult,
    DftCalculationResult,
    export_hpc_bundle,
    run_automated_analysis,
    run_dft_calculation,
)
from .presets import (
    DFT_PRESETS,
    DftPreset,
    convert_energy,
    convert_kspacing,
    estimate_resources,
    list_presets_payload,
    resolve_dft_settings,
)

__all__ = [
    "AutomatedAnalysisResult",
    "DFT_PRESETS",
    "DftCalculationResult",
    "DftPreset",
    "build_mp_index",
    "check_index_updates",
    "convert_energy",
    "convert_kspacing",
    "estimate_resources",
    "export_hpc_bundle",
    "fetch_structure",
    "get_baderkit_home",
    "get_engine_status",
    "get_index_status",
    "get_mp_index_path",
    "install_engine",
    "list_presets_payload",
    "load_config",
    "resolve_dft_settings",
    "run_automated_analysis",
    "run_dft_calculation",
    "save_mp_api_key",
    "search_local_index",
    "search_local_index_paged",
    "search_materials",
    "search_materials_fast",
    "search_materials_paged",
]
