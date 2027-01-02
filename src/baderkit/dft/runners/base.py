# -*- coding: utf-8 -*-
"""Shared DFT runner dataclass and protocol."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class DftJobResult:
    engine: str
    workdir: Path
    pseudo_charge_path: Path
    ae_charge_path: Path
    elf_path: Path | None = None
    final_energy_ev: float | None = None
    scf_energies: list[float] = field(default_factory=list)
    stdout_log: str = ""


class DftRunner(ABC):
    name: str

    @abstractmethod
    def write_inputs(
        self, structure, workdir: Path, preset: str = "efficiency"
    ) -> Path:
        """Write ready-to-run DFT input files (and optional SLURM script)."""

    @abstractmethod
    def run(
        self,
        structure,
        workdir: Path,
        preset: str = "efficiency",
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> DftJobResult:
        """Execute SCF + pseudo/AE/ELF post-processing."""
