# -*- coding: utf-8 -*-
"""JSON-serializable scene state shared by Python plotters and the desktop UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class CameraState:
    hkl: tuple[int, int, int] = (1, 0, 0)
    rotation: float = 0.0
    distance: float = 12.0
    parallel_projection: bool = True
    position: tuple[float, float, float] | None = None
    target: tuple[float, float, float] | None = None
    up: tuple[float, float, float] | None = None


@dataclass
class LightState:
    color: str = "#FFFFFF"
    intensity: float = 1.0
    pbr: bool = True
    background_color: str = "#111318"
    show_lattice: bool = True
    lattice_thickness: float = 1.5
    show_axes: bool = True


@dataclass
class SupercellBounds:
    a_min: float = 0.0
    a_max: float = 1.0
    b_min: float = 0.0
    b_max: float = 1.0
    c_min: float = 0.0
    c_max: float = 1.0
    repeat_atoms: bool = True
    repeat_bonds: bool = True
    repeat_polyhedra: bool = True
    repeat_lattice: bool = True
    repeat_isosurface: bool = True
    repeat_overlays: bool = True


@dataclass
class AtomStyle:
    show: bool = True
    wrap_atoms: bool = True
    radii_scale: float = 0.35
    metallicness: float = 0.15
    roughness: float = 0.25
    show_labels: bool = False
    visible_atoms: list[int] | None = None
    color_overrides: dict[str, str] = field(default_factory=dict)
    radius_overrides: dict[str, float] = field(default_factory=dict)


@dataclass
class BondStyle:
    show: bool = True
    radius: float = 0.08
    cutoff_scale: float = 1.2
    color: str | None = None
    roughness: float = 0.45


@dataclass
class PolyhedraStyle:
    show: bool = False
    opacity: float = 0.35
    center_species: list[str] | None = None
    cutoff_scale: float = 1.25


@dataclass
class SurfaceLayer:
    id: str = "primary"
    grid_name: str = "reference_grid"
    iso_value: float = 0.5
    visible: bool = True
    show_negative: bool = False
    negative_iso_value: float | None = None
    color: str = "#BA8E23"
    negative_color: str = "#2F7ED8"
    colormap: str = "viridis"
    use_solid_color: bool = True
    opacity: float = 0.85
    show_caps: bool = True
    cap_opacity: float = 0.85
    cap_color_mode: str = "solid"  # "solid" | "colormap"
    cap_colormap: str = "viridis"
    cap_reverse_cmap: bool = False
    smooth: bool = True
    smooth_iterations: int = 20
    metallicness: float = 0.0
    roughness: float = 0.72
    downsample: int = 1
    upsample: int = 1


@dataclass
class SlicePlane:
    id: str = "slice_0"
    hkl: tuple[int, int, int] = (0, 0, 1)
    offset: float = 0.5
    grid_name: str = "reference_grid"
    colormap: str = "viridis"
    visible: bool = False
    resolution: int = 120
    show_contours: bool = True
    contour_levels: int = 10
    opacity: float = 0.9


@dataclass
class SceneState:
    camera: CameraState = field(default_factory=CameraState)
    lighting: LightState = field(default_factory=LightState)
    bounds: SupercellBounds = field(default_factory=SupercellBounds)
    atoms: AtomStyle = field(default_factory=AtomStyle)
    bonds: BondStyle = field(default_factory=BondStyle)
    polyhedra: PolyhedraStyle = field(default_factory=PolyhedraStyle)
    surfaces: list[SurfaceLayer] = field(default_factory=lambda: [SurfaceLayer()])
    slices: list[SlicePlane] = field(default_factory=list)
    visible_basins: list[int] = field(default_factory=list)
    visible_atoms_basins: list[int] = field(default_factory=list)
    visible_features: list[int] = field(default_factory=list)
    basin_mode: str = "auto"  # "auto" | "bader" | "atom" | "feature" | "all"
    show_voronoi: bool = False
    voronoi_opacity: float = 0.35
    show_critical_points: bool = False
    show_cp_connectors: bool = False
    cp_types: list[str] = field(
        default_factory=lambda: ["maxima", "saddle2", "saddle1", "minima"]
    )
    cp_connector_types: list[str] = field(default_factory=lambda: ["saddle2_maxima"])
    critical_point_radius: float = 0.2
    show_manifold_zero_flux: bool = False
    show_manifold_minima_walls: bool = False
    manifold_opacity: float = 0.45
    manifold_line_width: float = 0.03
    cp_colors: dict[str, str] = field(
        default_factory=lambda: {
            "maxima": "#BD0020",
            "saddle2": "#BD9E00",
            "saddle1": "#00BD9D",
            "minima": "#0020BD",
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneState":
        def _tuple3(val, default):
            if val is None:
                return default
            return (val[0], val[1], val[2])

        def _filter(dc_cls, d):
            allowed = {f.name for f in fields(dc_cls)}
            return {k: v for k, v in (d or {}).items() if k in allowed}

        cam_d = _filter(CameraState, data.get("camera"))
        cam_d["hkl"] = _tuple3(cam_d.get("hkl"), (1, 0, 0))
        if cam_d.get("position") is not None:
            cam_d["position"] = tuple(cam_d["position"])
        if cam_d.get("target") is not None:
            cam_d["target"] = tuple(cam_d["target"])
        if cam_d.get("up") is not None:
            cam_d["up"] = tuple(cam_d["up"])

        surfaces = [
            SurfaceLayer(**_filter(SurfaceLayer, s))
            for s in (data.get("surfaces") or [])
        ]
        if not surfaces:
            surfaces = [SurfaceLayer()]

        slices = []
        for s in data.get("slices") or []:
            sd = _filter(SlicePlane, s)
            sd["hkl"] = _tuple3(sd.get("hkl"), (0, 0, 1))
            slices.append(SlicePlane(**sd))

        return cls(
            camera=CameraState(**cam_d),
            lighting=LightState(**_filter(LightState, data.get("lighting"))),
            bounds=SupercellBounds(**_filter(SupercellBounds, data.get("bounds"))),
            atoms=AtomStyle(**_filter(AtomStyle, data.get("atoms"))),
            bonds=BondStyle(**_filter(BondStyle, data.get("bonds"))),
            polyhedra=PolyhedraStyle(**_filter(PolyhedraStyle, data.get("polyhedra"))),
            surfaces=surfaces,
            slices=slices,
            visible_basins=list(data.get("visible_basins") or []),
            visible_atoms_basins=list(data.get("visible_atoms_basins") or []),
            visible_features=list(data.get("visible_features") or []),
            basin_mode=str(data.get("basin_mode", "auto")),
            show_voronoi=bool(data.get("show_voronoi", False)),
            voronoi_opacity=float(data.get("voronoi_opacity", 0.35)),
            show_critical_points=bool(data.get("show_critical_points", False)),
            show_cp_connectors=bool(data.get("show_cp_connectors", False)),
            cp_types=list(
                data.get("cp_types") or ["maxima", "saddle2", "saddle1", "minima"]
            ),
            cp_connector_types=list(
                data.get("cp_connector_types") or ["saddle2_maxima"]
            ),
            critical_point_radius=float(data.get("critical_point_radius", 0.2)),
            show_manifold_zero_flux=bool(data.get("show_manifold_zero_flux", False)),
            show_manifold_minima_walls=bool(
                data.get("show_manifold_minima_walls", False)
            ),
            manifold_opacity=float(data.get("manifold_opacity", 0.45)),
            manifold_line_width=float(data.get("manifold_line_width", 0.03)),
            cp_colors={
                "maxima": "#BD0020",
                "saddle2": "#BD9E00",
                "saddle1": "#00BD9D",
                "minima": "#0020BD",
                **{str(k): str(v) for k, v in (data.get("cp_colors") or {}).items()},
            },
        )

    def update(self, patch: dict[str, Any]) -> "SceneState":
        """Apply a partial nested dict update and return a validated SceneState."""
        merged = self.to_dict()
        if "show_lattice" in patch:
            merged["lighting"] = {
                **merged["lighting"],
                "show_lattice": bool(patch["show_lattice"]),
            }
        for key, value in patch.items():
            if key not in merged:
                continue
            if isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        updated = SceneState.from_dict(merged)
        self.__dict__.update(updated.__dict__)
        return self
