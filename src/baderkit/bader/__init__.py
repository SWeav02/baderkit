# -*- coding: utf-8 -*-

__all__ = ["Bader"]


def __getattr__(name: str):
    if name == "Bader":
        from .bader import Bader

        globals()[name] = Bader
        return Bader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
