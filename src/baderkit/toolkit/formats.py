# -*- coding: utf-8 -*-
"""Lightweight format definitions and pure-Python helpers with no heavy imports."""

from enum import Enum
from pathlib import Path


class Format(str, Enum):
    vasp = "vasp"
    cube = "cube"
    hdf5 = "hdf5"
    xsf = "xsf"
    elk = "elk"

    @property
    def writer(self):
        return {
            Format.vasp: "write_vasp",
            Format.cube: "write_cube",
            Format.hdf5: "to_hdf5",
            Format.xsf: "write_xsf",
        }[self]

    @property
    def reader(self):
        return {
            Format.vasp: "from_vasp",
            Format.cube: "from_cube",
            Format.hdf5: "from_hdf5",
            Format.xsf: "from_xsf",
            Format.elk: "from_elk",
        }[self]

    @property
    def suffix(self):
        return {
            Format.vasp: "",
            Format.cube: ".cube",
            Format.hdf5: ".h5",
            Format.xsf: ".xsf",
            Format.elk: ".OUT",
        }[self]


def write_padded_tsv(
    filepath: Path | str,
    columns: list[str],
    rows: list[list[str]],
    footer_lines: list[str] | None = None,
) -> None:
    """Write tab-separated columns padded to max column width without pandas."""
    col_widths = [len(col) for col in columns]
    for row in rows:
        for i, val in enumerate(row):
            if len(val) > col_widths[i]:
                col_widths[i] = len(val)

    with open(filepath, "w") as f:
        header = "\t".join(f"{col:<{col_widths[i]}}" for i, col in enumerate(columns))
        f.write(header + "\n")
        for row in rows:
            line = "\t".join(f"{val:<{col_widths[i]}}" for i, val in enumerate(row))
            f.write(line + "\n")
        if footer_lines:
            f.write("\n")
            for line in footer_lines:
                f.write(line + "\n")
