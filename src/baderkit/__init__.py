# -*- coding: utf-8 -*-
import logging
from importlib import metadata

# Version and Logging
__version__ = metadata.version("baderkit")

logging.getLogger(__name__).addHandler(logging.NullHandler())

_LAZY_IMPORTS = {
    "Bader": (".bader.bader", "Bader"),
    "Grid": (".toolkit.grid", "Grid"),
    "Structure": (".toolkit.structure", "Structure"),
}

# hide other imports
__all__ = ["Bader", "Structure", "Grid"]


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        import importlib

        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return __all__
