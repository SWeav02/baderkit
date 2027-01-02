# -*- coding: utf-8 -*-

__all__ = ["VtkPlotter"]


def __getattr__(name: str):
    if name == "VtkPlotter":
        from .base import VtkPlotter

        globals()["VtkPlotter"] = VtkPlotter
        return VtkPlotter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
