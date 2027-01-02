# Automated DFT Workflow (Materials Project + QE / GPAW)

BaderKit includes an **optional, zero-core-dependency** automation module (`baderkit.dft`) that lets you fetch a crystal structure from the **Materials Project**, run **Quantum ESPRESSO (QE)** or **GPAW**, and pipe the results directly into BaderKit analyses.

## Henkelman Charge/Basin Convention (Default)

Following the recommendation of Henkelman et al.:

- **Reported charges (`charge_grid`)** are always integrated from the **smooth pseudo valence density** (`plot_num=0` in QE; `calc.get_pseudo_density()` in GPAW).
- **Basin boundaries (`reference_grid`)** are determined from the **all-electron PAW reconstructed density** (`plot_num=17` in QE; `calc.get_all_electron_density(gridrefinement=4)` in GPAW) for `Bader`, or from the **ELF** (`plot_num=8` / `gpaw.elf.ELF`) for `Badelf`, `ElfLabeler`, `ElfRadii`, and `BasinOverlap`.

## Presets

The default preset is **`efficiency`** (SSSP Efficiency PBE cutoffs + PAW all-electron core density):

| Preset | Purpose |
|---|---|
| `fast` | Quick exploratory calculations on coarse k-meshes |
| `efficiency` | **Default** — balanced SSSP Efficiency PBE cutoffs + AE density |
| `accurate` | Dense k-mesh, tight SCF convergence, fine AE/ELF FFT grids |

For large cells, BaderKit estimates resource requirements and warns you before launching locally; you can export a ready-to-submit **HPC / SLURM input bundle** with `export_hpc_bundle(...)`.

## Optional Auto-Installation

DFT engines are **never** required for core `baderkit`. Install them into an isolated `~/.baderkit/envs/` folder on demand (via `micromamba`, no admin privileges required):

```bash
# Check detected installations
baderkit dft status

# Auto-install Quantum ESPRESSO + SSSP Efficiency (PBE) pseudopotentials
baderkit dft install qe

# Auto-install GPAW + ASE + gpaw-data (Linux/macOS)
baderkit dft install gpaw
```

!!! warning "GPAW on Windows"
    GPAW does not provide native Windows binaries. On Windows, use **Quantum ESPRESSO** natively or run GPAW inside **WSL2**.

## CLI & Python Usage

=== "CLI"
    ```bash
    export MP_API_KEY="your_materials_project_key"
    baderkit dft mp-search Ca2N
    baderkit dft run mp-149 --engine qe --preset efficiency --analysis bader
    ```

=== "Python"
    ```python
    from baderkit.dft import search_materials, run_automated_analysis

    hits = search_materials("Ca2N", api_key="your_mp_api_key")
    result = run_automated_analysis(
        material_id=hits[0]["material_id"],
        api_key="your_mp_api_key",
        engine="qe",
        preset="efficiency",
        analysis_type="badelf",
    )
    print(result.analysis.atom_charges)
    ```

API keys can optionally be stored in your OS keyring with `pip install "baderkit[dft]"` (otherwise saved to `~/.baderkit/config.json` with `0600` permissions).
