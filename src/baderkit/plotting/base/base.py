# -*- coding: utf-8 -*-

import io
import multiprocessing as mp
import sys
from abc import ABC
from itertools import product
from multiprocessing import Queue
from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from numpy.typing import NDArray

from baderkit.toolkit.structure import Structure


def _export_html(queue: Queue, plotter: pv.Plotter):
    queue.put(plotter.export_html(filename=None))


class VtkPlotter(ABC):

    def __init__(
        self,
        structure: Structure,
        off_screen: bool = False,
        qt_plotter: bool = False,
        qt_frame=None,
        show_lattice=True,
        lattice_thickness: bool = 0.1,
        background_color: str = "#FFFFFF",
        view_hkl: list[int] = [1, 0, 0],
        show_axes=True,
        parallel_projection=True,
        pbr=True,
        anti_aliasing: str | None = "ssaa",
        depth_peeling: bool = False,
        light_color="white",
        light_intensity=0.2,
        camera_dist: float = None,
        **kwargs,
    ):
        """
        The base class that all other plotter classes inherit from. It is an
        abstract class that should not be called directly.

        Parameters
        ----------
        off_screen : bool, optional
            Whether or not the plotter should be in offline mode. The default is False.
        qt_plotter : bool, optional
            Whether or not the plotter will use pyvistaqt for qt applications
        qt_frame
            If using pyvistaqt, the QFrame to link the plotter to.

        """
        # sort and relabel structure for consistency
        structure.relabel_sites()
        # create initial class variables
        self.structure = structure
        self.off_screen = off_screen
        self.qt_plotter = qt_plotter
        self.qt_frame = qt_frame
        self._show_lattice = show_lattice

        self._lattice_thickness = lattice_thickness
        self._background_color = background_color
        self._show_axes = show_axes
        self._parallel_projection = parallel_projection
        self._pbr = pbr
        self._anti_aliasing = anti_aliasing
        self._depth_peeling = depth_peeling

        if not pbr:
            true_light_intensity = light_intensity / 2.0
        else:
            true_light_intensity = light_intensity
        self._light = pv.Light(
            light_type="headlight",
            shadow_attenuation=0.0,
            color=pv.Color(light_color),
            intensity=true_light_intensity,
        )
        self._pbr_light = pv.Light(
            light_type="headlight",
            shadow_attenuation=0.0,
            color=pv.Color(light_color),
            intensity=true_light_intensity,
        )  # additional light because pbr causes the light to be much more dim
        if not pbr:
            self._pbr_light.switch_off()
        self._light_color = pv.Color(light_color)
        self._light_intensity = light_intensity

        # generate initial plotter
        self._suppressing = False
        self.plotter = None
        self.soft_rebuild()
        h, k, l = view_hkl
        self.set_camera_to_hkl(h, k, l, dist=camera_dist)

    def __setattr__(self, name, value):

        # get plotter object if it exists and suppress rendering
        plotter = getattr(self, "plotter", None)
        suppressing = getattr(self, "_suppressing", False)
        if plotter is not None and not suppressing:
            plotter.suppress_rendering = True

        super().__setattr__(name, value)

        if plotter is not None and not suppressing:
            plotter.suppress_rendering = False

    ###########################################################################
    # Properties and Setters
    ###########################################################################

    @property
    def show_lattice(self) -> bool:
        """

        Returns
        -------
        bool
            Whether or not to display the outline of the unit cell.

        """
        return self._show_lattice

    @show_lattice.setter
    def show_lattice(self, show_lattice: bool):
        actor = self.plotter.actors["lattice"]
        actor.visibility = show_lattice
        self._show_lattice = show_lattice

    @property
    def lattice_thickness(self) -> float:
        """

        Returns
        -------
        float
            The thickness of the lines outlining the unit cell.

        """
        return self._lattice_thickness

    @lattice_thickness.setter
    def lattice_thickness(self, lattice_thickness: float):
        actor = self.plotter.actors["lattice"]
        actor.prop.line_width = lattice_thickness
        self._lattice_thickness = lattice_thickness

    @property
    def background_color(self) -> str:
        """

        Returns
        -------
        str
            The color of the plot background as a hex code, rgb array, or color
            string.

        """
        return self._background_color

    @background_color.setter
    def background_color(self, background_color: str):
        self.plotter.set_background(background_color)
        self._background_color = background_color

    @property
    def light_color(self) -> str:
        """

        Returns
        -------
        str
            The color of the light shining on the scene as a hex code, rgb array,
            or color string.

        """
        return self._light_color

    @light_color.setter
    def light_color(self, light_color: str):
        color = pv.Color(light_color)
        self._light.SetColor(color.float_rgb)
        self._pbr_light.SetColor(color.float_rgb)
        self._light_color = color

    @property
    def light_intensity(self) -> float:
        """

        Returns
        -------
        str
            The intensity of the light on the scene from 0-1

        """
        return self._light_intensity

    @light_intensity.setter
    def light_intensity(self, light_intensity: float):
        # if pbr is off, the light is reflected much more strongly. We divide
        # by 2 for visual clarity
        if not self.pbr:
            true_light_intensity = light_intensity / 2.0
        else:
            true_light_intensity = light_intensity

        self._light.SetIntensity(true_light_intensity)
        self._pbr_light.SetIntensity(true_light_intensity)
        self._light_intensity = light_intensity

    @property
    def show_axes(self) -> bool:
        """

        Returns
        -------
        bool
            Whether or not to show the axis widget.

        """
        return self._show_axes

    @show_axes.setter
    def show_axes(self, show_axes: bool):
        if not show_axes:
            self.plotter.hide_axes()
        else:
            self.plotter.show_axes_all()
        self._show_axes = show_axes

    @property
    def parallel_projection(self) -> bool:
        """

        Returns
        -------
        bool
            If True, a parallel projection scheme will be used rather than
            perspective.

        """
        return self._parallel_projection

    @parallel_projection.setter
    def parallel_projection(self, parallel_projection: bool):
        if parallel_projection:
            self.plotter.renderer.enable_parallel_projection()
        else:
            self.plotter.renderer.disable_parallel_projection()
        self._parallel_projection = parallel_projection

    @property
    def pbr(self) -> bool:
        """

        Returns
        -------
        bool
            If True, physically based rendering will be used

        """
        return self._pbr

    @pbr.setter
    def pbr(self, pbr: bool):
        self._pbr = pbr
        if pbr:
            self._pbr_light.switch_on()
        else:
            self._pbr_light.switch_off()
        # pbr is set when adding a mesh, so we need to rebuild
        self.soft_rebuild()

    @property
    def anti_aliasing(self) -> str | None:
        """
        Returns
        -------
        str | None
            Anti-aliasing technique ('ssaa', 'msaa', 'fxaa') or None if disabled.
        """
        return self._anti_aliasing

    @anti_aliasing.setter
    def anti_aliasing(self, anti_aliasing: str | None):
        if anti_aliasing:
            self.plotter.enable_anti_aliasing(anti_aliasing)
        else:
            self.plotter.disable_anti_aliasing()
        self._anti_aliasing = anti_aliasing

    @property
    def depth_peeling(self) -> bool:
        """
        Returns
        -------
        bool
            Whether depth peeling is enabled for accurate translucent rendering.
        """
        return self._depth_peeling

    @depth_peeling.setter
    def depth_peeling(self, depth_peeling: bool):
        if depth_peeling:
            self.plotter.enable_depth_peeling()
        else:
            self.plotter.disable_depth_peeling()
        self._depth_peeling = depth_peeling

    def set_camera_to_hkl(self, h, k, l, rotation=0.0, dist=None):
        normal = self.structure.get_cart_from_miller(h, k, l)

        _, origin, _ = self.plotter.get_default_cam_pos()

        if dist is None:
            reset = True
            dist = 5
        else:
            reset = False
        # Define distance from object
        camera_pos = origin + normal * dist

        # get an appropriate view up
        z_axis = np.array([0, 0, 1])
        view_up = z_axis - np.dot(z_axis, normal) * normal
        norm_proj_z = np.linalg.norm(view_up)
        if norm_proj_z < 1e-14:
            # fallback to y-axis if view direction is exactly perpendicular to
            # the z direction
            y_axis = np.array([0, 1, 0])
            view_up = y_axis - np.dot(y_axis, normal) * normal

        self.plotter.set_viewup(view_up)
        self.plotter.set_focus(origin)
        self.plotter.set_position(camera_pos)
        # reset camera to fit well
        if reset:
            self.plotter.reset_camera()

        self._camera_hkl = (h, k, l)
        self._camera_rotation = rotation
        self._camera_distance = self.plotter.camera.distance

    def set_camera_to_vector(self, normal, origin=None, rotation=0.0, dist=None):

        if origin is None:
            _, origin, _ = self.plotter.get_default_cam_pos()
        # Define distance from object
        if dist is None:
            reset = True
            dist = 5
        else:
            reset = False
        camera_pos = origin + normal * dist

        # get an appropriate view up
        z_axis = np.array([0, 0, 1])
        view_up = z_axis - np.dot(z_axis, normal) * normal
        norm_proj_z = np.linalg.norm(view_up)
        if norm_proj_z < 1e-14:
            # fallback to y-axis if view direction is exactly perpendicular to
            # the z direction
            y_axis = np.array([0, 1, 0])
            view_up = y_axis - np.dot(y_axis, normal) * normal

        self.plotter.set_viewup(view_up)
        self.plotter.set_focus(origin)
        self.plotter.set_position(camera_pos)

        # reset camera to fit well
        if reset:
            self.plotter.reset_camera()

    ###########################################################################
    # Mesh Generation
    ###########################################################################

    @staticmethod
    def _wrap_near_edge(frac_coord: NDArray, tol: float = 0.01) -> NDArray:
        """
        Generates translationally equivalent atoms if coords are exactly on an edge
        of the lattice

        Parameters
        ----------
        frac_coord : NDArray
            The fractiona coordinates of a single atom to wrap.
        tol : float, optional
            The tolerance in fractional coords to consider an atom on an edge
            of the unit cell. The default is 1e-08.

        Returns
        -------
        NDArray
            The fractional coordinates of the atom wrapped at edges.

        """
        transforms = [
            [0, 1] if abs(x) < tol else [0, -1] if abs(x - 1) < tol else [0]
            for x in frac_coord
        ]

        shifts = set(product(*transforms))
        return [np.array(frac_coord) + np.array(shift) for shift in shifts], shifts

    @staticmethod
    def _wrap_group_near_edge_shifts(frac_coords, tol=0.01):
        transforms = []

        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for k in (-1, 0, 1):
                    shift = np.array((i, j, k), dtype=float)
                    coords = frac_coords + shift

                    # point-wise interior test
                    interior = np.all((coords > tol) & (coords < 1 - tol), axis=1)

                    if np.any(interior):
                        transforms.append(shift)

        return np.array(transforms)

    def _add_lattice_mesh(self) -> pv.PolyData:
        """
        Generates the mesh representing the outline of the unit cell.

        Returns
        -------
        pv.PolyData
            A pyvista mesh representing the outline of the unit cell.

        """
        # get the lattice matrix
        a, b, c = self.structure.lattice.matrix
        # get the corners of the matrix
        corners = [
            np.array([0, 0, 0]),
            a,
            b,
            c,
            a + b,
            a + c,
            b + c,
            a + b + c,
        ]
        # get the indices indicating edges of the lattice
        edges = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 5),
            (2, 4),
            (2, 6),
            (3, 5),
            (3, 6),
            (4, 7),
            (5, 7),
            (6, 7),
        ]
        # generate lines with pv
        lines = []
        for i, j in edges:
            line = pv.Line(corners[i], corners[j])
            lines.append(line)
        # combine and return
        lattice_mesh = pv.merge(lines)
        self.plotter.add_mesh(
            lattice_mesh,
            line_width=self.lattice_thickness,
            color="k",
            name="lattice",
        )

    def _add_axes_widget(self, plotter, show_axes):
        """Construct a custom oblique lattice axes widget."""
        lattice = np.asarray(self.structure.lattice.matrix, dtype=float)

        assembly = vtk.vtkPropAssembly()
        origin = np.zeros(3)
        labels = ["a", "b", "c"]
        colors = ["red", "green", "blue"]

        for vec, label, color in zip(lattice, labels, colors):
            # get normalized lattice direction
            direction = vec / np.linalg.norm(vec)

            # Create arrow mesh
            arrow = pv.Arrow(
                start=origin,
                direction=direction,
                tip_length=0.22,
                tip_radius=0.1,
                shaft_radius=0.04,
            )
            # add to vtk assembly
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(arrow)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(pv.Color(color).float_rgb)
            assembly.AddPart(actor)

            # Create Caption
            caption = vtk.vtkCaptionActor2D()
            caption.SetCaption(label)

            # place at end of arrow and remove default offset
            caption.SetAttachmentPoint(direction[0], direction[1], direction[2])
            caption.SetPosition(0.0, 0.0)

            # Remove border and leader line
            caption.BorderOff()
            caption.LeaderOff()
            caption.ThreeDimensionalLeaderOff()

            # Remove padding to border
            caption.SetPadding(0)

            # Set color, font, etc.
            text_prop = caption.GetCaptionTextProperty()
            text_prop.SetColor(pv.Color(color).float_rgb)
            text_prop.SetFontSize(16)
            text_prop.BoldOn()
            text_prop.ShadowOff()
            text_prop.SetJustificationToCentered()
            text_prop.SetVerticalJustificationToBottom()

            # Keep text size set
            caption.GetTextActor().SetTextScaleModeToNone()

            # add to vtk assembly
            assembly.AddPart(caption)

        # Add center ball
        ball = pv.Sphere(radius=0.1, center=origin)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(ball)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(pv.Color("light grey").float_rgb)
        assembly.AddPart(actor)

        # Add a box to keep widget centered
        bounds_size = 2.1
        box = pv.Cube(
            center=(0, 0, 0),
            x_length=bounds_size,
            y_length=bounds_size,
            z_length=bounds_size,
        )
        box_mapper = vtk.vtkPolyDataMapper()
        box_mapper.SetInputData(box)
        box_actor = vtk.vtkActor()
        box_actor.SetMapper(box_mapper)
        box_actor.GetProperty().SetOpacity(0.0)  # fully invisible
        assembly.AddPart(box_actor)

        # Add widget
        plotter.add_orientation_widget(
            assembly,
            viewport=(0.0, 0.0, 0.25, 0.25),
            interactive=False,
        )

        plotter.show_axes = show_axes

    def _create_plotter(self) -> pv.Plotter:
        if self.plotter is not None:
            return self.plotter
        if self.qt_plotter:
            from pyvistaqt import QtInteractor

            assert self.qt_frame is not None, "A frame must be set to use qt"
            plotter = QtInteractor(self.qt_frame)
        elif self.off_screen:
            plotter = pv.Plotter(off_screen=True)
        else:
            from pyvistaqt import BackgroundPlotter

            plotter = BackgroundPlotter()
        # add light
        plotter.add_light(self._light)
        plotter.add_light(self._pbr_light)
        self.plotter = plotter

        return plotter

    def _create_plot(self) -> pv.Plotter:
        """
        Generates a pyvista.Plotter object from the current class variables.
        This is called when the class is first instanced and generally shouldn't
        be called again.

        Returns
        -------
        plotter : pv.Plotter
            A pyvista Plotter object with the base lattice required for viewing

        """
        # if we already have a plotter, just return it
        plotter = self._create_plotter()

        # set background
        plotter.set_background(self.background_color)

        # add lattice
        self._add_lattice_mesh()
        self.show_lattice = self.show_lattice

        # create axes widget
        self._add_axes_widget(plotter, self.show_axes)
        self.show_axes = self.show_axes

        # set camera perspective type
        if self.parallel_projection:
            plotter.renderer.enable_parallel_projection()

        # ensure lighting is correct for pbr setting
        self.light_intensity = self.light_intensity

        # set rendering quality options
        if self.anti_aliasing:
            plotter.enable_anti_aliasing(self.anti_aliasing)
        if self.depth_peeling:
            plotter.enable_depth_peeling()

        return plotter

    ###########################################################################
    # Helper Functions
    ###########################################################################

    def show(self):
        """
        Renders the plot to a window. After closing the window, a new instance
        must be created to plot again. Pressing q pauses the rendering allowing
        changes to be made without fully exiting.

        Returns
        -------
        None.

        """

        self.plotter.show()

    def rebuild(self) -> pv.Plotter:
        """
        Builds a new pyvista plotter object representing the current state of
        the Plotter class.

        Returns
        -------
        pv.Plotter
            A pyvista Plotter object representing the current state of the
            StructurePlotter class.

        """
        self.plotter = None
        plotter = self._create_plotter()
        plotter.suppress_rendering = True
        self._suppressing = True
        self._create_plot()
        plotter.suppress_rendering = False
        self._suppressing = True

    def soft_rebuild(self) -> pv.Plotter:
        """
        reuilds the current pyvista plotter object with current settings.

        Returns
        -------
        pv.Plotter
            A pyvista Plotter object representing the current state of the
            StructurePlotter class.

        """
        plotter = self.plotter
        if plotter is None:
            plotter = self._create_plotter()
        plotter.suppress_rendering = True
        self._suppressing = True
        self._create_plot()
        plotter.suppress_rendering = False
        self._suppressing = True

    def get_plot_html(self) -> str:
        """
        Creates an html string representing the current state of the StructurePlotter
        class.

        Returns
        -------
        str
            The html string representing the current StructurePlotter class.

        """
        if sys.platform == "win32":
            # We can return the html directly without opening a subprocess. And
            # we need to because the "fork" start method doesn't work
            html_plotter = self.plotter.export_html(filename=None)
            return html_plotter.read()
        # BUG-FIX: On Linux and maybe MacOS, pyvista's export_html must be run
        # as a main process. To do this within our streamlit apps, we use python's
        # multiprocess to run the process as is done in [stpyvista](https://github.com/edsaac/stpyvista/blob/main/src/stpyvista/trame_backend.py)
        ctx = mp.get_context("fork")
        queue = ctx.Queue(maxsize=1)
        process = ctx.Process(target=_export_html, args=(queue, self.plotter))
        process.start()
        html_plotter = queue.get().read()
        process.join()
        return html_plotter

    def get_plot_screenshot(
        self,
        filename: str | Path | io.BytesIO = None,
        transparent_background: bool = None,
        return_img: bool = True,
        window_size: tuple[int, int] = None,
        scale: int = None,
    ) -> NDArray[float]:
        """
        Creates a screenshot of the current state of the StructurePlotter class.
        This is a wraparound of pyvista's screenshot method

        Parameters
        ----------
        filename: str | Path | io.BytesIO
            Location to write image to. If None, no image is written.

        transparent_background: bool
            Whether to make the background transparent.
            The default is looked up on the plotter’s theme.

        return_img: bool
            If True, a numpy.ndarray of the image will be returned. Defaults to
            True.

        window_size: tuple[int, int]
            Set the plotter’s size to this (width, height) before taking the
            screenshot.

        scale: int
            Set the factor to scale the window size to make a higher resolution image. If None this will use the image_scale property on this plotter which defaults to one.

        Returns
        -------
        NDArray[float]
            Array containing pixel RGB and alpha. Sized:

            [Window height x Window width x 3] if transparent_background is set to False.

            [Window height x Window width x 4] if transparent_background is set to True.

        """

        plotter = self.plotter

        # if our plotter is not currently rendered, we want to temporarily set
        # it to be off screen to take the screenshot, then set it back
        plotter.render()
        screenshot = plotter.screenshot(
            filename=filename,
            transparent_background=transparent_background,
            return_img=return_img,
            window_size=window_size,
            scale=scale,
        )

        return screenshot

    def _set_camera_tight(self, padding=0.0, adjust_render_window=True):
        """
        Adjust the camera parallel_scale to fit the actors tightly,
        without changing the camera position, focal point, or view direction.
        """
        camera = self.plotter.camera
        ren = camera._renderer
        x0, x1, y0, y1, z0, z1 = ren.bounds

        # Compute aspect ratio
        ren.ComputeAspect()
        aspect = ren.GetAspect()

        # Bounding box size
        bbox_size = np.array([x1 - x0, y1 - y0, z1 - z0])

        # Use current camera view up and direction
        viewup = np.array(camera.GetViewUp())
        direction = np.array(camera.GetFocalPoint()) - np.array(camera.GetPosition())
        direction /= np.linalg.norm(direction)
        horizontal = np.cross(direction, viewup)

        # Project bounding box onto camera plane axes
        vert_dist = abs(bbox_size @ viewup)
        horiz_dist = abs(bbox_size @ horizontal)

        # Set parallel scale
        ps = max(horiz_dist / aspect[0], vert_dist) / 2
        camera.parallel_scale = ps * (1 + padding)

        # Reset clipping planes
        camera._renderer.ResetCameraClippingRange(x0, x1, y0, y1, z0, z1)

        if adjust_render_window:
            ren_win = ren.GetRenderWindow()
            size = list(ren_win.GetSize())
            size_ratio = size[0] / size[1]
            tight_ratio = horiz_dist / vert_dist
            resize_ratio = tight_ratio / size_ratio
            if resize_ratio < 1:
                size[0] = round(size[0] * resize_ratio)
            else:
                size[1] = round(size[1] / resize_ratio)
            ren_win.SetSize(size)

    def to_scene_state(self):
        """Serialize core lighting and camera settings to a backend-agnostic SceneState."""
        from baderkit.plotting.scene.state import (
            CameraState,
            LightState,
            SceneState,
        )

        hkl = tuple(int(x) for x in getattr(self, "_camera_hkl", (1, 0, 0)))
        bg = (
            self._background_color
            if isinstance(self._background_color, str)
            else pv.Color(self._background_color).hex_rgb
        )
        lc = (
            self._light_color.hex_rgb
            if hasattr(self._light_color, "hex_rgb")
            else str(self._light_color)
        )
        return SceneState(
            camera=CameraState(
                hkl=hkl,
                rotation=float(getattr(self, "_camera_rotation", 0.0)),
                distance=float(getattr(self, "_camera_distance", 12.0)),
                parallel_projection=bool(self._parallel_projection),
            ),
            lighting=LightState(
                color=lc,
                intensity=float(self._light_intensity),
                pbr=bool(self._pbr),
                background_color=bg,
                show_lattice=bool(self._show_lattice),
                lattice_thickness=float(self._lattice_thickness),
                show_axes=bool(self._show_axes),
            ),
        )
