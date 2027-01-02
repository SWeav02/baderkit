# BaderKit Studio (Multi-Tab GUI)

BaderKit Studio is a lightweight, modern, VESTA-style multi-tab desktop workspace built on a single shared WebGL2 renderer (Three.js) and a local `baderkit-server` sidecar.

## Highlights

- **Multi-tab, memory-bounded workspace:** Open many large volumetric grids simultaneously with **one shared WebGL2 context**, deduplicated `GridStore` caching, and automatic LRU disk-memmap spilling when RAM exceeds the configurable soft budget (default 1.5 GB).
- **Full Python API access:** Run `Bader`, `Badelf`, `ElfLabeler`, `ElfRadii`, `BasinOverlap`, and `CriticalPoints`, plus Grid Toolkit operations (`sum`, `diff`, `split`, `regrid`, `convert`, `make_elf`).
- **Interactive visualization:** Streamed binary `Float32` isosurfaces (with fast low-res preview while dragging sliders), 2D crystallographic `(h, k, l)` slice heatmaps with contour lines, bonds/polyhedra, and clickable results tables that isolate basins/atoms directly in 3D.
- **Saveable `.bkit` sessions:** Save and restore multi-tab workspaces (tabs, styles, cameras, summaries, and optionally embedded grids).
- **Optional DFT automation:** Search the Materials Project and run Quantum ESPRESSO or GPAW directly into BaderKit analysis tabs (see [DFT Automation](dft_automation.md)).

## Installation

=== "Standalone Desktop Installer (Recommended)"
    Pre-built, self-contained installers bundle Python and `baderkit-server` so **no Python setup is required**:

    - **Windows (primary):** `.exe` (NSIS) / `.msi`
    - **Linux (primary):** `.deb` / `.AppImage`
    - **macOS (secondary):** `.dmg`

    !!! note "Unsigned Builds"
        Desktop installers are currently **unsigned**. On Windows SmartScreen or macOS Gatekeeper, confirm the prompt ("More info" → "Run anyway") to launch.

=== "Python Package (`baderkit gui`)"
    ```bash
    pip install "baderkit[gui]"
    baderkit gui
    ```

    This starts the lightweight local sidecar server and opens the exact same BaderKit Studio workspace in your browser—no PyQt5 or VTK required.

    Useful options:
    - `--port 8765` — Choose a fixed port (`0` picks an ephemeral port)
    - `--max-ram 2048` — Configure soft RAM budget (MB) before spilling cold tabs
    - `--no-browser` — Run headless for remote forwarding
    - `--legacy-qt` — Launch the legacy PyQt5/PyVistaQt GUI (requires `pip install "baderkit[legacy-gui]"`)

## Keyboard & Workflow Tips

- Click **+ Open Grid** to load VASP (`CHGCAR`/`ELFCAR`), Cube, XSF, Elk, or HDF5 grids.
- Switch between open tabs without duplicating GPU memory; inactive tabs under memory pressure display a `disk` badge and re-hydrate transparently on click.
- Use **Save .bkit** / **Load .bkit** to share or reopen multi-tab sessions.
- Export active tabs as `.glb`, `.stl`, `.obj`, standalone interactive `.html`, `.json`, or `.tsv`.
