# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the lean self-contained baderkit-server desktop sidecar."""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

datas = [
    ("../../src/baderkit/ui/server/static", "baderkit/ui/server/static"),
]
datas += collect_data_files("pymatgen.core")

hiddenimports = [
    "baderkit.ui.server",
    "baderkit.plotting.scene",
    "baderkit.dft",
]
hiddenimports += collect_submodules("baderkit.bader")
hiddenimports += collect_submodules("baderkit.elf_analysis")
hiddenimports += collect_submodules("baderkit.global_numba")

a = Analysis(
    ["../../src/baderkit/ui/server/__main__.py"],
    pathex=["../../src"],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PyQt5",
        "PyQt6",
        "PySide6",
        "qtpy",
        "pyvista",
        "pyvistaqt",
        "vtk",
        "matplotlib",
        "tkinter",
        "IPython",
        "jupyter",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="baderkit-server",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
