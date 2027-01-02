<!-- This displays the BaderKit Logo -->
<p align="center" href=https://github.com/SWeav02/baderkit>
   <img src="https://github.com/SWeav02/baderkit/blob/main/docs/images/full_title.svg?raw=true" width="700" style="max-width: 700px;">
</p>

<p align="center">
    <!-- Link to API documentation -->
    <a href="https://sweav02.github.io/baderkit/">
        <img src="https://img.shields.io/badge/-Tutorials%20%26%20Docs-/?logo=microsoft-academic&color=785abf&logoColor=white" alt="Docs badge">
    </a>
    <!-- Link to JOSS paper -->
    <a style="border-width:0" href="https://doi.org/10.21105/joss.09943">
        <img src="https://github.com/SWeav02/baderkit/blob/main/docs/images/joss_badge.svg" alt="DOI badge" >
    </a>
</p>


## About

BaderKit is a python implementation of Bader's Atomic Theory of Atoms in Molecules. It is largely based on the algorithms of [Henkelman et. al.](https://theory.cm.utexas.edu/henkelman/code/bader/) at UT Austin. The app is maintained by the [Warren Lab](https://materials-lab.io/) at UNC Chapel Hill. For information on installation and use, see the [docs](https://sweav02.github.io/baderkit/).

## Desktop App & Optional DFT Automation

- **BaderKit Studio GUI:** Lightweight VESTA-style multi-tab desktop workspace with a single shared WebGL2 renderer, memory-bounded LRU disk spilling, saveable `.bkit` sessions, and full Python API access. Available both as standalone installers (Windows `.exe`/`.msi`, Linux `.deb`/`.AppImage`, and secondary macOS `.dmg` — currently unsigned) and via `pip install "baderkit[gui]" && baderkit gui`.
- **Optional Materials Project + QE/GPAW workflow:** Fetch structures by MP-ID/formula, auto-install Quantum ESPRESSO (SSSP Efficiency + PAW all-electron core density) or GPAW into `~/.baderkit/envs/`, and automatically pipe results into BaderKit (integrating reported charges from the smooth pseudo density per Henkelman's recommendation).

## Contributing

If you are interested in this project and have suggestions, please use our [Github's](https://github.com/SWeav02/baderkit) repositories Issues or Discussions tab. Any suggestions or discussion would be deeply appreciated!

## Citing

If you use BaderKit in your research, please consider citing our publications.
- BaderKit - https://joss.theoj.org/papers/10.21105/joss.09943
- BadELF - https://pubs.acs.org/doi/10.1021/jacs.3c10876

