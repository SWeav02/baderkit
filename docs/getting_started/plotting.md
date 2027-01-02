For some classes we provide simple plotting built using [PyVista](https://pyvista.org/). This is also used under the hood by our GUI. Plotting is currently limited to only a small set of BaderKit classes. For those that have been implemented, you can quickly access the plotter with the `to_plotter()` method. For example, with the `Bader` class you may do the following.

```Bash
from baderkit import Bader
bader = Bader.from_vasp()
plotter = bader.to_plotter()
```

This will run the Bader analysis and open a simple plotting window displaying a VTK plot of your object similar to below. The plotter can then be updated directly by changing its class properties. For more details see our [plotting tutorial](/baderkit/tutorials/other/plotting) and [Plotting API](/baderkit/api_reference/plotting/structure)

## Implemented Plotters

| Class Name | PyVista Plotter | Scene / WebGL / Mesh Export |
|------------|-----------------|-----------------------------|
| Structure  |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| Grid       |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| Bader      |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| Badelf     |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| ElfLabeler |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| ElfRadii   |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| BasinOverlap |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|
| CriticalPoints |:material-checkbox-marked-circle:{.green-check}|:material-checkbox-marked-circle:{.green-check}|

## Zero-VTK Export & 2D Slices

All grid-based plotters now support backend-agnostic exports built on the pure-Numba
`baderkit.plotting.scene` engine:

- `plotter.export_mesh("surface.glb")` — Export `.glb`, `.stl`, or `.obj`
- `plotter.export_webgl_html("view.html")` — Standalone interactive Three.js HTML
- `plotter.get_slice_data(hkl=(0, 0, 1), offset=0.5)` — 2D slice heatmap & contour lines
- `plotter.to_scene_state()` — JSON-serializable camera, surface, atom, and bond state

