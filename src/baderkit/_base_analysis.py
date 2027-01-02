# -*- coding: utf-8 -*-

import copy
import importlib
import json
import logging
from abc import ABC
from importlib import metadata
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from baderkit.global_numba.file_parsers import Format, load_pseudo
from baderkit.toolkit import Grid, Structure

# # This allows for Self typing and is compatible with python 3.10
Self = TypeVar("Self", bound="BaseAnalysis")


def serialize(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "as_dict"):
        return obj.as_dict()
    if isinstance(obj, list):
        obj = [serialize(i) for i in obj]
    return obj


class BaseAnalysis(ABC):
    """
    This is the base class that most analysis classes pull from. It covers the absolute
    basic methods and ensures similar structure throughout the package.

    Parameters
    ----------
    charge_grid : Grid
        The Grid object with the charge density that will be integrated.
    total_charge_grid : Grid | None, optional
        The Grid object used for determining vacuum regions in the system. For
        pseudopotential codes this represents the total electron density and should
        be provided whenever possible. If None, defaults to the charge_grid.
    reference_grid : Grid | None, optional
        The Grid object whose values will be used to construct the basins. This
        should typically only be set when partitioning functions other than the
        charge density (e.g. ELI-D, ELF, etc.).If None, defaults to the
        total_charge_grid.
    valence_counts : dict | None | False, optional
        A dictionary where each key is an atomic species in the system and each
        value is the number of valence electrons used in the pseudo potential.
        This is used for methods that calculate oxidation states.
        For all electron calculations, this can be set to False to automatically
        calculate based on atomic numbers.
    vacuum_tol : float | bool, optional
        If a float is provided, this is the value below which a point will
        be considered part of the vacuum. If a bool is provided, no vacuum
        will be used on False, and the default tolerance (0.001) will be used on True.

    """

    _base_reset_props = [
        "vacuum_mask",
        "num_vacuum",
        "vacuum_charge",
        "vacuum_volume",
        "structure",
    ]
    _reset_props = []
    _base_method_kwargs = [
        "vacuum_tol",
    ]
    _method_kwargs = []

    _base_summary_props = [
        "valence_counts",
        "spin_system",
        "num_vacuum",
        "vacuum_charge",
        "vacuum_volume",
        "structure",
    ]

    _summary_props = []

    _sub_methods = []

    def __init__(
        self,
        charge_grid: Grid,
        total_charge_grid: Grid | None = None,
        reference_grid: Grid | None = None,
        valence_counts: dict | None = None,
        vacuum_tol: float | bool = 1.0e-3,
        **kwargs,
    ):
        self._charge_grid = charge_grid

        # if no total charge is provided, use the base charge grid
        if total_charge_grid is None:
            total_charge_grid = charge_grid

        # if no reference grid is provided, use the total charge grid
        if reference_grid is None:
            reference_grid = total_charge_grid

        # ensure all grids have the same shape
        for x in range(3):
            assert (
                charge_grid.shape[x]
                == total_charge_grid.shape[x]
                == reference_grid.shape[x]
            ), "Differing grid sizes found. All grids must have the same shape."

        self._total_charge_grid = total_charge_grid
        self._reference_grid = reference_grid

        if valence_counts is False:
            valence_counts = {}
            # The user requests a full electron calculation
            for site in charge_grid.structure:
                valence_counts[site.specie.symbol] = getattr(site.specie, "number", 0)
        self._valence_counts = valence_counts

        # check if the total charge grid has values below 0
        if vacuum_tol is not False:
            if total_charge_grid.total.min() < 0:
                logging.warning(
                    "The charge grid used to detect vacuum has values below 0. This typically results from too low of a grid density and can cause incorrect partitions. Check results carefully."
                )

        # if vacuum tolerance is True, set it to the same default as above
        if vacuum_tol is True:
            self._vacuum_tol = 1.0e-3
        else:
            self._vacuum_tol = vacuum_tol

        # set hidden class variables. This allows us to cache properties and
        # still be able to recalculate them if needed, though that should only
        # be done by advanced users
        self._reset_properties()

    ###########################################################################
    # Set Properties
    ###########################################################################

    def _reset_properties(
        self,
        include_properties: list[str] = None,
        exclude_properties: list[str] = [],
    ):
        if include_properties is None:
            include_properties = self._reset_props + self._base_reset_props
        # get our final list of properties
        reset_properties = [
            i for i in include_properties if i not in exclude_properties
        ]
        # set corresponding hidden variable to None
        for prop in reset_properties:
            setattr(self, f"_{prop}", None)

    @property
    def structure(self) -> Structure:
        """

        Returns
        -------
        Structure
            The pymatgen structure basins are assigned to.

        """
        if self._structure is None:
            self._structure = self.reference_grid.structure.copy()
            self._structure.relabel_sites(ignore_uniq=True)
        return self._structure

    @property
    def species(self) -> list[str]:
        """

        Returns
        -------
        list[str]
            The species of each atom in the structure.
        """
        return [i.specie.symbol for i in self.structure]

    @property
    def charge_grid(self) -> Grid:
        """

        Returns
        -------
        Grid
            A Grid object with the charge density that will be integrated.

        """
        return self._charge_grid

    @charge_grid.setter
    def charge_grid(self, value: Grid):
        self._charge_grid = value
        self._reset_properties()

    @property
    def total_charge_grid(self) -> Grid:
        """

        Returns
        -------
        Grid
            A Grid object whose values are used to determine vacuum regions.

        """
        return self._total_charge_grid

    @total_charge_grid.setter
    def total_charge_grid(self, value: Grid):
        self._total_charge_grid = value
        self._reset_properties()

    @property
    def reference_grid(self) -> Grid:
        """

        Returns
        -------
        Grid
            A Grid object whose values are used to construct the basins.

        """
        return self._reference_grid

    @reference_grid.setter
    def reference_grid(self, value: Grid):
        self._reference_grid = value
        self._reset_properties()

    @property
    def valence_counts(self) -> dict | None:
        """

        Returns
        -------
        dict | None
            A dictionary where each key is an atomic species in the system and each
            value is the number of valence electrons used in the pseudo potential.
            This is used for methods that calculate oxidation states.

        """
        return self._valence_counts

    @valence_counts.setter
    def valence_counts(self, value: dict):
        self._valence_counts = value

    @property
    def vacuum_tol(self) -> float | bool:
        """

        Returns
        -------
        float
            The value below which a point will be considered part of the vacuum.
            The default is 0.001.

        """
        return self._vacuum_tol

    @vacuum_tol.setter
    def vacuum_tol(self, value: float | bool):
        self._vacuum_tol = value
        self._vacuum_mask = None
        self._num_vacuum = None
        self._vacuum_charge = None
        self._vacuum_volume = None

    ###########################################################################
    # Calculated Properties
    ###########################################################################

    @property
    def spin_system(self) -> str:
        """

        Returns
        -------
        str
            The spin system of the charge density in this calculation, i.e. polarized, not polarized, up, or down.

        """
        return self.charge_grid.spin_system

    @property
    def vacuum_charge(self) -> float:
        """

        Returns
        -------
        float
            The charge assigned to the vacuum.

        """
        if self._vacuum_charge is None:
            from baderkit.global_numba.basic import masked_sum

            self._vacuum_charge = (
                masked_sum(self.charge_grid.total, self.vacuum_mask)
                / self.charge_grid.ngridpts
            )
        return round(self._vacuum_charge, 10)

    @property
    def vacuum_volume(self) -> float:
        """

        Returns
        -------
        float
            The total volume assigned to the vacuum.

        """
        if self._vacuum_volume is None:
            self._vacuum_volume = (
                self.num_vacuum / self.reference_grid.ngridpts
            ) * self.structure.volume
        return round(self._vacuum_volume, 10)

    @property
    def vacuum_mask(self) -> NDArray[bool]:
        """

        Returns
        -------
        NDArray[bool]
            A mask representing the voxels that belong to the vacuum.

        """
        if self._vacuum_mask is None:
            # if vacuum tolerance is set to False, ignore vacuum
            if self.vacuum_tol is False:
                self._vacuum_mask = np.zeros(
                    self.total_charge_grid.shape, dtype=np.bool_
                )
            else:
                # get vacuum mask
                self._vacuum_mask = self.total_charge_grid.total < (
                    self.vacuum_tol * self.structure.volume  # normalize
                )
        return self._vacuum_mask

    @property
    def num_vacuum(self) -> int:
        """

        Returns
        -------
        int
            The number of vacuum points in the array

        """
        if self._num_vacuum is None:
            self._num_vacuum = np.count_nonzero(self.vacuum_mask)
        return self._num_vacuum

    ###########################################################################
    # From Methods
    ###########################################################################

    @classmethod
    def from_vasp(
        cls,
        charge_grid: Path | str | Grid = "CHGCAR",
        **kwargs,
    ) -> Self:
        """
        Creates a Bader class object from VASP files.

        Parameters
        ----------
        charge_grid : Path | str, optional
            The path to the CHGCAR like file that will be used for integrating charge.
            The default is "CHGCAR". Alternatively a Grid object can be provided.
        total_charge_grid : Grid | None, optional
            The path to the CHGCAR like file used for determining vacuum regions
            in the system. For pseudopotential codes this represents the total
            electron density and should be provided whenever possible.
            If None, defaults to the charge_grid.
        reference_grid : Path | None | str, optional
            The path to CHGCAR like file that will be used for partitioning.
            If None, the total charge file will be used for partitioning.
        pseudopotential_filename : Path | None | str | dict, optional
            The path to the POTCAR used for calculating oxidation states. Alternatively,
            a dictionary representing the valence counts of each atom in the system
            where each entry is the species symbol and each value is the number
            of electrons used for that species in the calculation. If None,
            any properties relying on valence counts will not be calculated.
        total_only: bool
            If true, only the first set of data in each file will be read. This
            increases speed and reduced memory usage as the other data is typically
            not used.
            Defaults to True.
        **kwargs : dict
            Keyword arguments to pass to the class.

        Returns
        -------
        Self
            A BaseAnalysis class object.

        """
        return cls.from_dynamic(charge_grid, format="vasp", **kwargs)

    @classmethod
    def from_cube(cls, **kwargs) -> Self:
        """
        Creates a Bader class object from .cube files.

        Parameters
        ----------
        charge_grid : Path | str, optional
            The path to the .cube like file that will be used for integrating charge.
        total_charge_grid : Grid | None, optional
            The path to the .cube like file used for determining vacuum regions
            in the system. For pseudopotential codes this represents the total
            electron density and should be provided whenever possible.
            If None, defaults to the charge_grid.
        reference_grid : Path | None | str, optional
            The path to .cube file that will be used for partitioning.
            If None, the total charge file will be used for partitioning.
        **kwargs : dict
            Keyword arguments to pass to the class.

        Returns
        -------
        Self
            A BaseAnalysis class object.

        """
        return cls.from_dynamic(format="cube", **kwargs)

    @classmethod
    def from_xsf(cls, **kwargs) -> Self:
        """
        Creates a Bader class object from .xsf files.

        Parameters
        ----------
        charge_grid : Path | str, optional
            The path to the .xsf like file that will be used for integrating charge.
        total_charge_grid : Grid | None, optional
            The path to the .xsf like file used for determining vacuum regions
            in the system. For pseudopotential codes this represents the total
            electron density and should be provided whenever possible.
            If None, defaults to the charge_grid.
        reference_grid : Path | None | str, optional
            The path to .xsf file that will be used for partitioning.
            If None, the total charge file will be used for partitioning.
        **kwargs : dict
            Keyword arguments to pass to the class.

        Returns
        -------
        Self
            A BaseAnalysis class object.

        """
        return cls.from_dynamic(format="xsf", **kwargs)

    @classmethod
    def from_elk(
        cls,
        geometry_file: Path | str = "GEOMETRY.OUT",
        charge_grid: Path | str = "RHO3D.OUT",
        reference_grid: Path | str | None = None,
        spin_grid: Path | str = None,
        **kwargs,
    ) -> Self:
        """
        Creates a Bader class object from elk .OUT files.

        Parameters
        ----------
        geometry_file : Path | str, optional
            The path to the GEOMETRY.OUT file representing the structure of the
            system.
        charge_grid : Path | str, optional
            The path to the .OUT file that will be used for integrating charge.
        spin_grid : Path | str, optional
            For spin polarized calculations and task 73, elk will output a
            MAG3D.OUT file which can be used to recover the spin-up/spin-down cahrge
            density. Note that there is no equivalent for the ELF.
            If None, only the total charge density will be loaded.
        total_charge_grid : Grid | None, optional
            ELK is an all electron code and the total charge grid should
            typically not be supplied.
        reference_grid : Path | None | str, optional
            The path to the .OUT file that will be used for partitioning. As ELK
            is an all-electron code, this should generally not be supplied for
            charge density partitioning. It must be supplied for ELF analysis however.
            If None, the total charge file will be used for partitioning.
        **kwargs : dict
            Keyword arguments to pass to the class.

        Returns
        -------
        Self
            A BaseAnalysis class object.

        """
        # we manually define the loading here because elk uses very different
        # file style from other codes
        charge_grid = Grid.from_elk(
            geometry_file=geometry_file,
            grid_file=charge_grid,
            spin_file=spin_grid,
        )
        if reference_grid is not None:
            reference_grid = Grid.from_elk(
                geometry_file=geometry_file,
                grid_file=reference_grid,
                spin_file=spin_grid,
            )
        return cls.from_dynamic(
            charge_grid=charge_grid,
            reference_grid=reference_grid,
            format="elk",
            **kwargs,
        )

    @classmethod
    def from_dynamic(
        cls,
        charge_grid: Path | str | Grid,
        total_charge_grid: Path | None | str | Grid = None,
        reference_grid: Path | None | str | Grid = None,
        format: Literal["vasp", "cube", None] = None,
        pseudopotential_filename: Path | None | list | str | bool = None,
        total_only: bool = True,
        valence_counts: dict | None = None,
        **kwargs,
    ) -> Self:
        """
        Creates a Bader class object from VASP or .cube files. If no format is
        provided the method will automatically try and determine the file type
        from the name

        Parameters
        ----------
        charge_grid : Path | str
            The path to the file containing the charge density that will be
            integrated.
        total_charge_grid : Grid | None, optional
            The path to the file used for determining vacuum regions
            in the system. For pseudopotential codes this represents the total
            electron density and should be provided whenever possible.
            If None, defaults to the charge_grid.
        reference_grid : Path | None | str, optional
            The path to the file that will be used for partitioning.
            If None, defaults to the total charge grid.
        pseudopotential_filename : Path | None | list | str | dict, optional
            The path(s) to the pseudopotentials used for calculating oxidation states.
            If a single path is provided, only one pseudopotential will be read.
            If a list is provided, each will be read in order.
            Alternatively, you can provide  a dictionary representing the valence
            counts of each atom in the system where each entry is the species
            symbol and each value is the number of electrons used for that species
            in the calculation. If None, any properties relying on valence counts
            will not be calculated.
        format : Literal["vasp", "cube", None], optional
            The format of the grids to read in. If None, the formats will be
            guessed from the file names.
        total_only: bool
            If true, only the first set of data in the file will be read. This
            increases speed and reduced memory usage as the other data is typically
            not used. This is only used if the file format is determined to be
            VASP, as cube files are assumed to contain only one set of data.
            Defaults to True.
        **kwargs : dict
            Keyword arguments to pass to the class.

        Returns
        -------
        Self
            A BaseAnalysis class object.

        """
        if isinstance(charge_grid, Grid):
            charge_grid = charge_grid
        else:
            charge_grid = Grid.from_dynamic(
                charge_grid, format=format, total_only=total_only
            )
        if total_charge_grid is None:
            total_charge_grid = None
        elif isinstance(total_charge_grid, Grid):
            total_charge_grid = total_charge_grid
        else:
            total_charge_grid = Grid.from_dynamic(
                total_charge_grid, format=format, total_only=total_only
            )
        if reference_grid is None:
            reference_grid = None
        elif isinstance(reference_grid, Grid):
            reference_grid = reference_grid
        else:
            reference_grid = Grid.from_dynamic(
                reference_grid, format=format, total_only=total_only
            )

        if valence_counts is None:
            valence_counts = load_pseudo(pseudopotential_filename)

        return cls(
            charge_grid=charge_grid,
            total_charge_grid=total_charge_grid,
            reference_grid=reference_grid,
            valence_counts=valence_counts,
            **kwargs,
        )

    def copy(self) -> Self:
        """

        Returns
        -------
        Self
            A deep copy of this Bader object.

        """
        return copy.deepcopy(self)

    ###########################################################################
    # Summary Methods
    ###########################################################################

    def _get_kwargs(self) -> dict:
        method_kwargs = {"version": metadata.version("baderkit")}
        method_kwargs.update(
            self._to_dict(
                self._base_method_kwargs + self._method_kwargs,
                serializable=True,
            )
        )
        for i in self._sub_methods:
            method = getattr(self, i)
            if method is None:
                continue
            method_kwargs.update(method._get_kwargs())
        return method_kwargs

    def to_dict(self, serializable: bool = False) -> dict:
        """

        Gets a summary dictionary of the analysis.

        """

        results = {"method_kwargs": self._get_kwargs()}

        for i in self._summary_props + ["base_summary_props"]:
            results[i] = self._to_dict(
                getattr(self, f"_{i}"), serializable=serializable
            )
        return results

    def _to_dict(
        self,
        props: list[str],
        serializable: bool,
    ):
        """
        A helper function to pull a list of properties into a dictionary for
        summary. This is expected to be used in most methods.

        Parameters
        ----------
        props : list[str]
            A list of strings representing the names of class properties to
            add to the results.

        Returns
        -------
        results : dict
            A dictionary of results matching the requested properties. Entries
            that are not found return as None.

        """
        results = {}
        for prop in props:
            if serializable:
                result = serialize(getattr(self, prop, None))
            else:
                result = getattr(self, prop, None)
            results[prop] = result
        return results

    def to_json(self, **kwargs) -> str:
        """
        Creates a JSON string representation of the results, typically for writing
        results to file.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments for the to_dict method.

        Returns
        -------
        str
            A JSON string representation of the BadELF results.

        """
        return json.dumps(self.to_dict(serializable=True, **kwargs))

    def write_json(self, filepath: Path | str, **kwargs) -> None:
        """
        Writes results of the analysis to file in a JSON format.

        Parameters
        ----------
        filepath : Path | str
            The Path to write the results to.
        **kwargs : dict
            keyword arguments for the to_dict method.

        """
        filepath = Path(filepath)
        with open(filepath, "w") as json_file:
            json.dump(self.to_dict(serializable=True, **kwargs), json_file, indent=4)

    ###########################################################################
    # Volume Writing Methods
    ###########################################################################

    def _write_volume(
        self,
        volume_mask: NDArray[bool],
        filename: str | Path = "CHGCAR",
        suffix: str = "",
        write_grid: Literal[
            "charge_grid", "total_charge_grid", "reference_grid"
        ] = "charge_grid",
        output_format: str | Format = None,
        **writer_kwargs,
    ):
        """
        Writes the values in the provided mask for the requested grid.

        Parameters
        ----------
        volume_mask : NDArray[bool]
            A 3D array of the same shape as the grids that is True where values
            should be included.
        filepath : str | Path, optional
            The path to write the file to. Defaults to 'CHGCAR'
        suffix : str, optional
            A suffix to add to the path. Defaults to ''.
        write_grid : Literal["charge_grid", "total_charge_grid", "reference_grid"], optional
            The property name of the grid to write to file. Defaults to 'charge_grid'
        output_format : str | Format, optional
            The format to write with. If None, writes to source format stored in
            the Grid objects metadata.
            Defaults to None.

        """
        # ensure filename is a Path object
        filename = Path(filename)
        # add suffix
        filename = filename.with_name(
            filename.stem + suffix + "".join(filename.suffixes)
        )

        # get the data to use
        grid = getattr(self, write_grid, None)
        if grid is None:
            logging.warning(
                "Provided grid name does not exist. Defaulting to 'charge_grid'"
            )
            grid = self.charge_grid

        data_array = grid.total
        data_type = grid.data_type

        # copy data to avoid overwriting. Set data off of basin to 0
        data_array_copy = data_array.copy()
        data_array_copy[~volume_mask] = 0.0

        # create a new grid object with the masked data
        grid = Grid(
            structure=self.structure,
            data={"total": data_array_copy},
            data_type=data_type,
            sig_figs=grid.sig_figs,
        )

        # write file
        grid.write(filename=filename, output_format=output_format, **writer_kwargs)

    ###########################################################################
    # Plotting
    ###########################################################################
    def to_plotter(self, **kwargs):
        """

        Returns
        -------
        A BaderKit Plotter object for visualization.
        """

        # check for an existing plotter
        class_name = self.__class__.__name__ + "Plotter"
        # import method
        mod = importlib.import_module(f"baderkit.plotting")
        PlotterClass = getattr(mod, class_name, None)
        if PlotterClass is not None:
            return PlotterClass(self, **kwargs)

        raise NotImplementedError(
            f"No Plotter has been implemented for the {self.__class__.__name__} class"
        )
