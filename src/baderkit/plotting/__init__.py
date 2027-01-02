# -*- coding: utf-8 -*-

_LAZY_IMPORTS = {
    "BaderPlotter": (".bader", "BaderPlotter"),
    "BadelfPlotter": (".elf_analysis", "BadelfPlotter"),
    "BasinOverlapPlotter": (".elf_analysis", "BasinOverlapPlotter"),
    "CriticalPointsPlotter": (".critical_points", "CriticalPointsPlotter"),
    "ElfLabelerPlotter": (".elf_analysis", "ElfLabelerPlotter"),
    "ElfRadiiPlotter": (".elf_analysis", "ElfRadiiPlotter"),
    "GridPlotter": (".toolkit", "GridPlotter"),
    "StructurePlotter": (".toolkit", "StructurePlotter"),
    "SceneState": (".scene", "SceneState"),
}

__all__ = list(_LAZY_IMPORTS)


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        import importlib

        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
