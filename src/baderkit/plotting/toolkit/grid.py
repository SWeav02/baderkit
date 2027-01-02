# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from numpy.typing import NDArray

from baderkit.toolkit.grid import Grid

from .structure import StructurePlotter


class GridPlotter(StructurePlotter):
    """
    A convenience class for creating plots of crystal structures and isosurfaces
    using pyvista's package for VTK.

    Parameters
    ----------
    grid : Grid
        The Grid object to use for isosurfaces. The structure will be pulled
        from this grid.

    """

    def __init__(
        self,
        grid: Grid,
        show_surface=True,
        show_negative_surface: bool = False,
        show_caps=True,
        surface_opacity=0.8,
        cap_opacity=0.8,
        colormap="viridis",
        use_solid_surface_color=False,
        use_solid_cap_color=False,
        surface_color="#BA8E23",
        negative_surface_color="#1f77b4",
        cap_color="#BA8E23",
        iso_value=None,
        negative_iso_value: float | None = None,
        smooth_surface: bool = True,
        smooth_iterations: int = 30,
        smooth_pass_band: float = 0.1,
        smooth_shading: bool = True,
        surface_metallicness: float = 0.0,
        surface_roughness: float = 0.35,
        upsample_factor: float = 1.0,
        **structure_kwargs,
    ):
        self.grid = grid
        self._show_surface = show_surface
        self._show_negative_surface = show_negative_surface
        self._show_caps = show_caps
        self._surface_opacity = surface_opacity
        self._cap_opacity = cap_opacity
        self._colormap = colormap
        self._use_solid_surface_color = use_solid_surface_color
        self._use_solid_cap_color = use_solid_cap_color
        self._surface_color = pv.Color(surface_color)
        self._negative_surface_color = pv.Color(negative_surface_color)
        self._cap_color = pv.Color(cap_color)
        self._smooth_surface = smooth_surface
        self._smooth_iterations = int(smooth_iterations)
        self._smooth_pass_band = float(smooth_pass_band)
        self._smooth_shading = smooth_shading
        self._surface_metallicness = float(surface_metallicness)
        self._surface_roughness = float(surface_roughness)
        self._upsample_factor = max(1.0, float(upsample_factor))
        self._hidden_mask = None  # for Bader class

        self._min_val = grid.total.min() + 0.0000001
        self._max_val = grid.total.max()
        if iso_value is None:
            self._iso_value = (self._min_val + self._max_val) / 4
        else:
            self._iso_value = max(self.min_val, min(iso_value, self.max_val))
        self._negative_iso_value = negative_iso_value

        # meshes
        self._surface_mesh = None
        self._negative_surface_mesh = None
        self._surface_sorter = None
        self._cap_mesh = None
        self._slice_meshes = {}
        self._slice_planes = {}
        self._slice_hkls = {}

        # apply StructurePlotter kwargs
        super().__init__(structure=grid.structure, **structure_kwargs)

    @property
    def show_surface(self) -> bool:
        """

        Returns
        -------
        bool
            whether or not to display the isosurface.

        """
        return self._show_surface

    @show_surface.setter
    def show_surface(self, show_surface: bool):
        if show_surface != self.show_surface:
            self._show_surface = show_surface
            self._update_surface_actor()

    @property
    def show_caps(self) -> bool:
        """

        Returns
        -------
        bool
            Whether or not to display caps on the isosurface.

        """
        return self._show_caps

    @show_caps.setter
    def show_caps(self, show_caps: bool):
        if show_caps != self.show_caps:
            self._show_caps = show_caps
            self._update_cap_actor()

    @property
    def surface_opacity(self) -> float:
        """

        Returns
        -------
        float
            Opacity of the isosurface.

        """
        return self._surface_opacity

    @surface_opacity.setter
    def surface_opacity(self, surface_opacity: float):
        if surface_opacity == self.surface_opacity:
            return
        for actor_name in ("iso", "iso_neg"):
            actor = self.plotter.actors.get(actor_name, None)
            if actor is not None:
                actor.prop.opacity = surface_opacity
        self._surface_opacity = surface_opacity

    @property
    def cap_opacity(self) -> float:
        """

        Returns
        -------
        float
            Opacity of the caps.

        """
        return self._cap_opacity

    @cap_opacity.setter
    def cap_opacity(self, cap_opacity: float):
        if cap_opacity == self.cap_opacity:
            return
        actor = self.plotter.actors.get("cap", None)
        if actor is not None:
            actor.prop.opacity = cap_opacity
        self._cap_opacity = cap_opacity

    @property
    def colormap(self) -> str:
        """

        Returns
        -------
        str
            The colormap for the caps and isosurface. This is ignored when the
            surface or caps are set to use solid colors. Valid options are those
            available in matplotlib.

        """
        return self._colormap

    @colormap.setter
    def colormap(self, colormap: str):
        if colormap == self.colormap:
            return

        # update settings
        self._colormap = colormap
        self._update_clims_cmaps()

    @property
    def min_val(self) -> str:
        return self._min_val

    @min_val.setter
    def min_val(self, value: float):
        if value == self.min_val:
            return

        # update settings
        self._min_val = min(self.max_val, value)
        self._update_clims_cmaps()

    @property
    def max_val(self) -> str:
        return self._max_val

    @max_val.setter
    def max_val(self, value: float):
        if value == self.max_val:
            return

        # update settings
        self._max_val = max(self.min_val, value)
        self._update_clims_cmaps()

    @property
    def use_solid_surface_color(self) -> bool:
        """

        Returns
        -------
        bool
            whether or not to use a solid color for the isosurface.
        """
        return self._use_solid_surface_color

    # TODO: Figure out a way to set the cmap without remaking the surface?
    @use_solid_surface_color.setter
    def use_solid_surface_color(self, use_solid_surface_color: bool):
        if use_solid_surface_color != self.use_solid_surface_color:
            # update property
            self._use_solid_surface_color = use_solid_surface_color
            self._update_surface_actor()

    @property
    def use_solid_cap_color(self) -> bool:
        """

        Returns
        -------
        bool
            whether or not to use a solid color for the caps.
        """
        return self._use_solid_cap_color

    @use_solid_cap_color.setter
    def use_solid_cap_color(self, use_solid_cap_color: bool):
        if use_solid_cap_color != self.use_solid_cap_color:
            # update property
            self._use_solid_cap_color = use_solid_cap_color
            self._update_cap_actor()

    @property
    def surface_color(self) -> pv.Color:
        """

        Returns
        -------
        str
            The color to use for the surface as a hex string. This is ignored if
            the surface is not set to use solid colors.

        """
        return self._surface_color

    @surface_color.setter
    def surface_color(self, surface_color: str):
        color = pv.Color(surface_color)
        if color == self.surface_color:
            return
        self._surface_color = color
        if self._surface_sorter is not None and self.show_negative_surface:
            self._update_surface_actors()
            return
        actor = self.plotter.actors.get("iso", None)
        if actor is not None:
            actor.prop.color = color

    @property
    def cap_color(self) -> pv.Color:
        """

        Returns
        -------
        str
            The color to use for the caps as a hex string. This is ignored if
            the caps are not set to use solid colors.

        """
        return self._cap_color

    @cap_color.setter
    def cap_color(self, cap_color: str | NDArray):
        color = pv.Color(cap_color)
        if color == self.cap_color:
            return
        self._cap_color = color
        actor = self.plotter.actors.get("cap", None)
        if actor is not None:
            actor.prop.color = color

    @property
    def iso_value(self) -> float:
        """

        Returns
        -------
        float
            The value to set the isosurface to.

        """
        return self._iso_value

    @iso_value.setter
    def iso_value(self, iso_value: float):
        if iso_value == self.iso_value:
            return
        # make sure iso value is within range
        iso_value = max(self.min_val, min(iso_value, self.max_val))
        # update
        self._iso_value = iso_value
        self._update_grid_meshes()
        self._update_surface_actor()
        self._update_negative_surface_actor()
        self._update_cap_actor()

    @property
    def show_negative_surface(self) -> bool:
        """Whether to display the negative isosurface (e.g. for charge deformations)."""
        return self._show_negative_surface

    @show_negative_surface.setter
    def show_negative_surface(self, show_negative_surface: bool):
        if show_negative_surface != self._show_negative_surface:
            self._show_negative_surface = show_negative_surface
            if show_negative_surface and self._negative_surface_mesh is None:
                self._update_grid_meshes()
            self._update_negative_surface_actor()

    @property
    def negative_iso_value(self) -> float:
        """The isovalue for the negative surface (defaults to -iso_value)."""
        if self._negative_iso_value is None:
            return -self._iso_value
        return self._negative_iso_value

    @negative_iso_value.setter
    def negative_iso_value(self, value: float | None):
        self._negative_iso_value = value
        self._update_grid_meshes()
        self._update_negative_surface_actor()

    @property
    def negative_surface_color(self) -> pv.Color:
        """Solid color used for the negative isosurface."""
        return self._negative_surface_color

    @negative_surface_color.setter
    def negative_surface_color(self, color: str):
        color = pv.Color(color)
        if color == self._negative_surface_color:
            return
        self._negative_surface_color = color
        if self._surface_sorter is not None and self.show_surface:
            self._update_surface_actors()
            return
        actor = self.plotter.actors.get("iso_neg", None)
        if actor is not None:
            actor.prop.color = color

    @property
    def smooth_surface(self) -> bool:
        """Whether to apply volume-preserving Taubin smoothing to isosurface meshes."""
        return self._smooth_surface

    @smooth_surface.setter
    def smooth_surface(self, smooth_surface: bool):
        if smooth_surface != self._smooth_surface:
            self._smooth_surface = smooth_surface
            self._update_grid_meshes()
            self._update_surface_actor()
            self._update_negative_surface_actor()

    @property
    def smooth_iterations(self) -> int:
        """Number of Taubin smoothing iterations."""
        return self._smooth_iterations

    @smooth_iterations.setter
    def smooth_iterations(self, iterations: int):
        iterations = max(0, int(iterations))
        if iterations != self._smooth_iterations:
            self._smooth_iterations = iterations
            if self._smooth_surface:
                self._update_grid_meshes()
                self._update_surface_actor()
                self._update_negative_surface_actor()

    @property
    def smooth_pass_band(self) -> float:
        """Pass-band parameter for Taubin smoothing (smaller = stronger smoothing)."""
        return self._smooth_pass_band

    @smooth_pass_band.setter
    def smooth_pass_band(self, pass_band: float):
        pass_band = float(pass_band)
        if pass_band != self._smooth_pass_band:
            self._smooth_pass_band = pass_band
            if self._smooth_surface:
                self._update_grid_meshes()
                self._update_surface_actor()
                self._update_negative_surface_actor()

    @property
    def smooth_shading(self) -> bool:
        """Whether to interpolate vertex normals for smooth isosurface shading."""
        return self._smooth_shading

    @smooth_shading.setter
    def smooth_shading(self, smooth_shading: bool):
        if smooth_shading != self._smooth_shading:
            self._smooth_shading = smooth_shading
            self._update_surface_actor()
            self._update_negative_surface_actor()

    @property
    def surface_metallicness(self) -> float:
        """PBR metallicness for isosurfaces."""
        return self._surface_metallicness

    @surface_metallicness.setter
    def surface_metallicness(self, value: float):
        self._surface_metallicness = float(value)
        for actor_name in ("iso", "iso_neg"):
            actor = self.plotter.actors.get(actor_name, None)
            if actor is not None:
                actor.prop.metallic = self._surface_metallicness

    @property
    def surface_roughness(self) -> float:
        """PBR roughness for isosurfaces."""
        return self._surface_roughness

    @surface_roughness.setter
    def surface_roughness(self, value: float):
        self._surface_roughness = float(value)
        for actor_name in ("iso", "iso_neg"):
            actor = self.plotter.actors.get(actor_name, None)
            if actor is not None:
                actor.prop.roughness = self._surface_roughness

    @property
    def upsample_factor(self) -> float:
        """Grid upsampling multiplier applied via cubic spline interpolation before contouring."""
        return self._upsample_factor

    @upsample_factor.setter
    def upsample_factor(self, factor: float):
        factor = max(1.0, float(factor))
        if factor != self._upsample_factor:
            self._upsample_factor = factor
            self._make_structured_grid()
            self._update_grid_meshes()
            self._update_surface_actor()
            self._update_negative_surface_actor()
            self._update_cap_actor()

    def _create_plot(self) -> pv.Plotter():
        """
        Generates a pyvista.Plotter object from the current class variables.
        This is called when the class is first instanced and generally shouldn't
        be called again.

        Returns
        -------
        plotter : pv.Plotter
            A pyvista Plotter object representing the provided Structure object.

        """
        plotter = super()._create_plot()

        # generate initial surface meshes
        self._make_structured_grid()
        self._update_grid_meshes()
        self._update_surface_actors()
        self._update_cap_actor()
        for key, (hkl, d) in self._slice_hkls.items():
            self.add_slice(hkl, d, key)
        return plotter

    def _attach_depth_sorter(
        self, actor, mesh: pv.PolyData
    ) -> vtk.vtkDepthSortPolyData:
        sorter = vtk.vtkDepthSortPolyData()
        sorter.SetInputData(mesh)
        sorter.SetDirectionToBackToFront()
        sorter.SetDepthSortModeToBoundsCenter()
        sorter.SetCamera(self.plotter.camera)
        sorter.SortScalarsOff()
        actor.mapper.SetInputConnection(sorter.GetOutputPort())
        return sorter

    def _update_surface_actors(self):
        has_pos = (
            self.show_surface
            and self._surface_mesh is not None
            and self._surface_mesh.n_points > 0
        )
        has_neg = (
            self.show_negative_surface
            and self._negative_surface_mesh is not None
            and self._negative_surface_mesh.n_points > 0
        )

        # When both positive and negative translucent surfaces are displayed with
        # solid colors and GPU depth peeling is off, merge them into a single
        # camera-sorted mesh so overlapping lobes always blend in exact depth order.
        if (
            has_pos
            and has_neg
            and self.use_solid_surface_color
            and self.surface_opacity < 1.0
            and not self.depth_peeling
        ):
            pos = self._surface_mesh.copy(deep=False)
            neg = self._negative_surface_mesh.copy(deep=False)
            pos["iso_colors"] = np.tile(
                np.asarray(self.surface_color.int_rgb, dtype=np.uint8),
                (pos.n_points, 1),
            )
            neg["iso_colors"] = np.tile(
                np.asarray(self.negative_surface_color.int_rgb, dtype=np.uint8),
                (neg.n_points, 1),
            )
            combined = pv.merge([pos, neg], merge_points=False)
            combined.set_active_scalars("iso_colors")

            actor_neg = self.plotter.actors.get("iso_neg", None)
            if actor_neg is not None:
                self.plotter.remove_actor(actor_neg)

            actor = self.plotter.add_mesh(
                combined,
                scalars="iso_colors",
                rgb=True,
                opacity=self.surface_opacity,
                pbr=self.pbr,
                smooth_shading=False,
                metallic=self.surface_metallicness,
                roughness=self.surface_roughness,
                name="iso",
            )
            self._surface_sorter = self._attach_depth_sorter(actor, combined)
            actor.mapper.SelectColorArray("iso_colors")
            actor.mapper.SetScalarModeToUsePointFieldData()
            actor.mapper.SetColorModeToDirectScalars()
            return

        self._surface_sorter = None
        self._update_surface_actor()
        self._update_negative_surface_actor()

    def _update_surface_actor(self):
        if (
            self.show_surface
            and self.show_negative_surface
            and self._surface_mesh is not None
            and self._surface_mesh.n_points > 0
            and self._negative_surface_mesh is not None
            and self._negative_surface_mesh.n_points > 0
            and self.use_solid_surface_color
            and self.surface_opacity < 1.0
            and not self.depth_peeling
        ):
            self._update_surface_actors()
            return

        surface_kwargs = {
            "opacity": self.surface_opacity,
            "pbr": self.pbr,
            "smooth_shading": self.smooth_shading,
            "metallic": self.surface_metallicness,
            "roughness": self.surface_roughness,
            "name": "iso",
            "color": self.surface_color,
        }

        if not self.use_solid_surface_color:
            surface_kwargs.update(
                {
                    "scalars": "values",
                    "clim": [self.min_val, self.max_val],
                    "show_scalar_bar": False,
                    "colormap": self.colormap,
                }
            )

        if (
            self.show_surface
            and self._surface_mesh is not None
            and self._surface_mesh.n_points > 0
        ):
            if self.surface_opacity < 1.0 and not self.depth_peeling:
                surface_kwargs["smooth_shading"] = False
                actor = self.plotter.add_mesh(self._surface_mesh, **surface_kwargs)
                self._surface_sorter = self._attach_depth_sorter(
                    actor, self._surface_mesh
                )
            else:
                self.plotter.add_mesh(self._surface_mesh, **surface_kwargs)
        else:
            actor = self.plotter.actors.get("iso", None)
            if actor is not None:
                self.plotter.remove_actor(actor)

    def _update_negative_surface_actor(self):
        if (
            self.show_surface
            and self.show_negative_surface
            and self._surface_mesh is not None
            and self._surface_mesh.n_points > 0
            and self._negative_surface_mesh is not None
            and self._negative_surface_mesh.n_points > 0
            and self.use_solid_surface_color
            and self.surface_opacity < 1.0
            and not self.depth_peeling
        ):
            self._update_surface_actors()
            return

        neg_kwargs = {
            "opacity": self.surface_opacity,
            "pbr": self.pbr,
            "smooth_shading": self.smooth_shading,
            "metallic": self.surface_metallicness,
            "roughness": self.surface_roughness,
            "name": "iso_neg",
            "color": self.negative_surface_color,
        }

        if (
            self.show_negative_surface
            and self._negative_surface_mesh is not None
            and self._negative_surface_mesh.n_points > 0
        ):
            self.plotter.add_mesh(self._negative_surface_mesh, **neg_kwargs)
        else:
            actor = self.plotter.actors.get("iso_neg", None)
            if actor is not None:
                self.plotter.remove_actor(actor)

    def _update_cap_actor(self):
        cap_kwargs = {
            "opacity": self.cap_opacity,
            "pbr": self.pbr,
            "name": "cap",
            "color": self.cap_color,
        }
        if not self.use_solid_cap_color:
            cap_kwargs.update(
                {
                    "scalars": "values",
                    "clim": [self.min_val, self.max_val],
                    "show_scalar_bar": False,
                    "colormap": self.colormap,
                }
            )

        if self.show_caps and len(self._cap_mesh["values"]) > 0:
            self.plotter.add_mesh(self._cap_mesh, **cap_kwargs)
        else:
            actor = self.plotter.actors.get("cap", None)
            if actor is not None:
                self.plotter.remove_actor(actor)

    def _contour_and_smooth(self, value: float) -> pv.PolyData:
        mesh = self._structured_grid.contour([value]).triangulate()
        if self.smooth_surface and mesh.n_points > 0 and mesh.n_cells > 0:
            mesh = mesh.smooth_taubin(
                n_iter=self.smooth_iterations,
                pass_band=self.smooth_pass_band,
            )
        if self.smooth_shading and mesh.n_points > 0 and mesh.n_cells > 0:
            mesh = mesh.compute_normals(
                point_normals=True,
                cell_normals=False,
                inplace=False,
            )
        return mesh

    def _update_grid_meshes(self):
        """
        Updates the surface meshes to the provided iso_value


        Returns
        -------
        None.

        """

        self._surface_mesh = self._contour_and_smooth(self.iso_value)
        if self.show_negative_surface:
            self._negative_surface_mesh = self._contour_and_smooth(
                self.negative_iso_value
            )
        else:
            self._negative_surface_mesh = None
        if self.show_caps:
            self._cap_mesh = self._surface.contour_banded(
                2, rng=[self.iso_value, self.max_val], generate_contour_edges=False
            ).triangulate()
        else:
            self._cap_mesh = pv.PolyData()

    def _update_clims_cmaps(self):
        actors = ["iso", "cap"]
        actors.extend([f"{i}" for i in self._slice_meshes.keys()])
        for actor_str in actors:
            actor = self.plotter.actors.get(actor_str, None)
            if actor is not None:
                actor.mapper.scalar_range = (self.min_val, self.max_val)
                actor.mapper.lookup_table.cmap = self.colormap

    def _make_structured_grid(self) -> pv.StructuredGrid:
        """
        Creates a pyvista StructuredGrid object for making isosurfaces. This
        should generally only be called once

        Returns
        -------
        structured_grid : pv.StructuredGrid
            A pyvista StructuredGrid with values representing the grid data.

        """

        grid = self.grid
        if self.upsample_factor > 1.0:
            new_shape = np.round(grid.shape * self.upsample_factor).astype(np.int32)
            grid = grid.regrid(new_shape=new_shape)
        values = np.pad(grid.total, pad_width=((0, 1), (0, 1), (0, 1)), mode="wrap")
        shape = values.shape
        indices = np.indices(shape).reshape(3, -1, order="F").T
        points = grid.grid_to_cart(indices)

        # create structured grid
        structured_grid = pv.StructuredGrid()
        structured_grid.points = points
        structured_grid.dimensions = shape

        flat_values = values.ravel(order="F")
        # mask if any hidden mask exists
        if self._hidden_mask is not None:
            flat_values[self._hidden_mask] = -1

        structured_grid["values"] = flat_values

        # save and extract surface
        self._structured_grid = structured_grid
        self._surface = structured_grid.extract_surface(algorithm="dataset_surface")

    def add_slice(
        self,
        hkl: NDArray,
        d: float = 1.0,
        key=None,
    ):
        """
        Adds a slice of the grid to the plot. If a key is provided, this updates
        the corresponding slice rather than adding a new one.

        Parameters
        ----------
        hkl : NDArray
            The miller indices of the plane
        d : float
            The multiplier for the d-spacing of the plane
        key : int, optional
            A integer key for an existing plane to update. The default is None.

        """

        if key is not None:
            name = f"slice_{key}"
            assert (
                name in self._slice_meshes.keys()
            ), "Key must correspond to an existing slice"
        else:
            if len(self._slice_meshes.keys()) > 0:
                idx = max(list(self._slice_meshes.keys())) + 1
            else:
                idx = 0
            name = f"slice_{idx}"

        h, k, l = hkl
        # get normal vector in cart coords
        normal = self.structure.get_cart_from_miller(h, k, l)
        n = self.structure.lattice.d_hkl(hkl)
        origin = normal * n * d
        slice_plane = self._structured_grid.slice(normal=normal, origin=origin)

        self._slice_meshes[name] = slice_plane
        self._slice_planes[name] = (origin, normal)
        self._slice_hkls[name] = (hkl, d)
        # get key if no
        # create plotter
        self.plotter.add_mesh(
            slice_plane,
            scalars="values",
            cmap=self.colormap,
            clim=(self.min_val, self.max_val),
            show_scalar_bar=False,
            name=name,
        )

    def remove_slice(self, key):
        name = f"slice_{key}"
        if name in self._slice_meshes.keys():
            del self._slice_meshes[name]
            del self._slice_planes[name]
            del self._slice_hkls[name]
        actor = self.plotter.actors.get(name, None)
        if actor is not None:
            self.plotter.remove_actor(actor)

    def plot_slice(
        self,
        key,
        include_atoms: bool = True,
        filename: Path = None,
        **write_kwargs,
    ):
        """
        Generates a pyvista plot of a slice at the requested miller plane. If
        a filename is provided, the plot is written and no plot object is returned.

        Parameters
        ----------
        key : int
            The key of the plane to plot
        include_atoms : bool, optional
            Whether or not atoms should be incuded. Only atoms whose sphere mesh
            is sliced by the plane are included. The default is True.
        filename : Path, optional
            The filename to write the plot to if desired. The default is None.
        **write_kwargs
            any additional keyword arguments to provide to the plot writer.

        Returns
        -------
        p : pv.plotter | None
            the pyvista plot of the slice or None if a filename was provided.

        """
        if key is not None:
            name = f"slice_{key}"
            assert (
                name in self._slice_meshes.keys()
            ), "Key must correspond to an existing slice"
        # create plotter
        mesh = self._slice_meshes[name]

        p = StructurePlotter(
            structure=self.structure,
            off_screen=True,
            show_axes=False,
            show_lattice=False,
        )
        p.plotter.add_mesh(
            mesh,
            scalars="values",
            cmap=self.colormap,
            clim=(self.min_val, self.max_val),
            show_scalar_bar=False,
        )

        origin, normal = self._slice_planes[name]
        # if desired, add any atoms that sit on/near the plane
        if include_atoms:
            # get wrapped atom points
            atom_poly = p._wrapped_atom_poly
            points = atom_poly.points
            include_coords = np.zeros(len(points), dtype=np.bool_)
            for wrap_idx, (atom_idx, center) in enumerate(
                zip(self._map_wrapped_to_atoms, points)
            ):

                radius = self.atom_radii[atom_idx] * self.radii_scale
                dist = np.dot(center - origin, normal)
                if abs(dist) >= radius:
                    continue
                # otherwise add
                include_coords[wrap_idx] = True

            # get atom colors
            atom_colors = self.atom_colors[self._map_wrapped_to_atoms]
            # get alpha values
            alpha = self.atom_opacities[self._map_wrapped_to_atoms]
            # set alpha to zero at unwanted atoms
            alpha[~include_coords] = 0.0
            # update poly data scalars
            atom_poly["atom_colors"] = np.column_stack((atom_colors, alpha))
            atom_poly["atom_radii"] = (
                self.atom_radii[self._map_wrapped_to_atoms] * self.radii_scale
            )

            # generate glyphs
            glyphs = atom_poly.glyph(
                geom=self._sphere_mesh, scale="atom_radii", orient=False
            )

            # add the atom glyphs to our plotter. This automatically overwrites any
            # previous meshes
            p.plotter.add_mesh(
                glyphs,
                scalars="atom_colors",
                rgb=True,
                name="atom_glyphs",
                pbr=self.pbr,
            )
        else:
            # otherwise, remove all atoms from the plot
            visible = p.atom_opacities
            visible[:] = 0.0
            p.atom_opacities = visible

        # set camera to be perpendicular
        p.set_camera_to_vector(origin=origin, normal=normal)
        p._set_camera_tight()

        if filename is not None:
            p.get_plot_screenshot(filename=filename, **write_kwargs)
        else:
            image = p.get_plot_screenshot(return_image=True, **write_kwargs)
            return image

    def get_slice_data(
        self,
        hkl: tuple[int, int, int] = (0, 0, 1),
        offset: float = 0.5,
        resolution: int = 120,
        contour_levels: int = 10,
    ) -> dict:
        """Extract a 2D crystallographic (h, k, l) slice with optional contour lines."""
        from baderkit.plotting.scene.mesh_builder import build_slice_plane

        return build_slice_plane(
            self.grid,
            hkl=hkl,
            offset=offset,
            resolution=resolution,
            contour_levels=contour_levels,
        )

    def export_mesh(self, filename: str | Path, downsample: int = 1) -> Path:
        """Export the current isosurface to .glb, .stl, or .obj using pure-Numba extraction."""
        from baderkit.plotting.scene import (
            build_isosurface,
            export_glb,
            export_obj,
            export_stl,
        )

        path = Path(filename)
        mesh = build_isosurface(
            self.grid,
            iso_value=float(self._iso_value),
            smooth=bool(self._smooth_surface),
            smooth_iterations=int(self._smooth_iterations),
            downsample=downsample,
        )
        ext = path.suffix.lower()
        if ext == ".stl":
            return export_stl(mesh, path)
        if ext == ".obj":
            return export_obj(mesh, path)
        if ext == ".glb":
            rgb = self._surface_color.float_rgb
            return export_glb(
                mesh,
                path,
                color=(rgb[0], rgb[1], rgb[2], float(self._surface_opacity)),
            )
        raise ValueError(f"Unsupported mesh format '{ext}'. Use .glb, .stl, or .obj.")

    def export_webgl_html(self, filename: str | Path, downsample: int = 1) -> Path:
        """Export a standalone interactive Three.js HTML visualization (no VTK needed)."""
        from baderkit.plotting.scene import (
            build_atoms_and_bonds,
            build_isosurface,
            export_webgl_html,
        )

        state = self.to_scene_state()
        atoms_data = build_atoms_and_bonds(
            self.grid.structure,
            atom_style=state.atoms,
            bond_style=state.bonds,
            bounds=state.bounds,
            polyhedra_style=state.polyhedra,
        )
        mesh = build_isosurface(
            self.grid,
            iso_value=float(self._iso_value),
            smooth=bool(self._smooth_surface),
            smooth_iterations=int(self._smooth_iterations),
            downsample=downsample,
        )
        return export_webgl_html(
            atoms_data=atoms_data,
            filename=filename,
            surface_mesh=mesh,
            surface_color=self._surface_color.hex_rgb,
            surface_opacity=float(self._surface_opacity),
        )

    def to_scene_state(self):
        """Serialize grid, surface, atom, bond, and camera state to SceneState."""
        from baderkit.plotting.scene.state import SurfaceLayer

        state = super().to_scene_state()
        state.surfaces = [
            SurfaceLayer(
                id="primary",
                grid_name=getattr(self, "_grid_name", "reference_grid"),
                iso_value=float(self._iso_value),
                visible=bool(self._show_surface),
                show_negative=bool(self._show_negative_surface),
                negative_iso_value=self._negative_iso_value,
                color=(
                    self._surface_color.hex_rgb
                    if hasattr(self._surface_color, "hex_rgb")
                    else str(self._surface_color)
                ),
                negative_color=(
                    self._negative_surface_color.hex_rgb
                    if hasattr(self._negative_surface_color, "hex_rgb")
                    else str(self._negative_surface_color)
                ),
                colormap=str(self._colormap),
                use_solid_color=bool(self._use_solid_surface_color),
                opacity=float(self._surface_opacity),
                show_caps=bool(self._show_caps),
                cap_opacity=float(self._cap_opacity),
                smooth=bool(self._smooth_surface),
                smooth_iterations=int(self._smooth_iterations),
                metallicness=float(self._surface_metallicness),
                roughness=float(self._surface_roughness),
            )
        ]
        return state
