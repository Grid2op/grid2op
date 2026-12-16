# Copyright (c) 2019-2020, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import copy
import os
import warnings
import json
from importlib.metadata import version as _distribution_version, PackageNotFoundError

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from packaging import version
from typing import Tuple, Optional, Any, Dict, Type, Union, TYPE_CHECKING


if TYPE_CHECKING:
    # for type hints to avoid circular import
    from grid2op.Action._backendAction import _BackendAction
    from grid2op.Environment import BaseEnv  
    from grid2op.Action import CompleteAction
    from grid2op.Observation import CompleteObservation
    
try:
    from typing import Self
except ImportError:
    # python version is probably bellow 3.11
    from typing_extensions import Self # type: ignore
    
import grid2op
from grid2op.dtypes import dt_int, dt_float, dt_bool
from grid2op.Exceptions import (
    EnvError,
    IncorrectNumberOfElements,
    IncorrectNumberOfLoads,
    IncorrectNumberOfGenerators,
    BackendError,
    IncorrectNumberOfLines,
    Grid2OpException,
)
from grid2op.Space import GridObjects, ElTypeInfo, DEFAULT_N_BUSBAR_PER_SUB, DEFAULT_ALLOW_DETACHMENT
from grid2op.Environment.protection.protection_solver import compute_engaged, cascade_iteration


# grid files written in the MATPOWER format, which has no storage table of its own: lightsim2grid reads the
# ``mpc.storage`` table PowerModels.jl adds to it only from this version on
_MATPOWER_GRID_FILES = ("grid.m", "grid.mat")
_LIGHTSIM2GRID_MATPOWER_STORAGE = (1, 3, 3)


def _lightsim2grid_version() -> Optional[version.Version]:
    """version of lightsim2grid, or ``None`` if it is not installed (it is never imported here)"""
    try:
        return version.parse(_distribution_version("lightsim2grid"))
    except (PackageNotFoundError, version.InvalidVersion):
        return None


def _hint_storage_not_loaded(backend_cls: type, path: Union[os.PathLike, str]) -> str:
    """explains why the storage units of the environment were not loaded, when the reason is known
    (an empty string otherwise)"""
    is_lightsim = any(el.__module__.split(".")[0] == "lightsim2grid" for el in backend_cls.__mro__)
    if not is_lightsim:
        return ""
    if not any(os.path.exists(os.path.join(path, el)) for el in _MATPOWER_GRID_FILES):
        return ""
    ls_version = _lightsim2grid_version()
    if ls_version is None or ls_version.release >= _LIGHTSIM2GRID_MATPOWER_STORAGE:
        return ""
    min_version = ".".join(str(el) for el in _LIGHTSIM2GRID_MATPOWER_STORAGE)
    return (f" The grid of this environment is a MATPOWER file and lightsim2grid {ls_version} does not read the "
            f"storage units (\"mpc.storage\" table) it contains: please upgrade lightsim2grid to version "
            f"{min_version} or above.")


# TODO method to get V and theta at each bus, could be in the same shape as check_kirchoff
class Backend(GridObjects, ABC):
    """
    INTERNAL

    .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        Unless if you want to code yourself a backend this is not recommend to alter it
        or use it directly in any way.

        If you want to code a backend, an example is given in :class:`PandaPowerBackend` (
        or in the repository lightsim2grid on github)

    This documentation is present mainly for exhaustivity. It is not recommended to manipulate a Backend
    directly. Prefer using an :class:`grid2op.Environment.Environment`

    This is a base class for each :class:`Backend` object.
    It allows to run power flow smoothly, and abstract the method of computing cascading failures.
    This class allow the user or the agent to interact with an power flow calculator, while relying on dedicated
    methods to change the power grid behaviour.

    It is NOT recommended to use this class outside the Environment.

    An example of a valid backend is provided in the :class:`PandaPowerBackend`.

    All the abstract methods (that need to be implemented for a backend to work properly) are (more information given
    in the :ref:`create-backend-module` page):

    - :func:`Backend.load_grid` (called once per episode, or if :func:`Backend.reset` is implemented, once for the entire 
       lifetime of the environment)
    - :func:`Backend.apply_action` (called once per episode -initialization- and at least once per step)
    - :func:`Backend.runpf` (called once per episode -initialization- and at least once per step)
    - :func:`Backend.get_topo_vect` (called once per episode -initialization- and at least once per step)
    - :func:`Backend.generators_info` (called once per episode -initialization- and at least once per step)
    - :func:`Backend.loads_info`  (called once per episode -initialization- and at least once per step)
    - :func:`Backend.lines_or_info`  (called once per episode -initialization- and at least once per step)
    - :func:`Backend.lines_ex_info`  (called once per episode -initialization- and at least once per step)

    And optionally:

    - :func:`Backend.reset`  will reload the powergrid from the hard drive by default. This is rather slow and we
      recommend to overload it.
    - :func:`Backend.close` (this is mandatory if your backend implementation (`self._grid`) is relying on some
      c / c++ code that do not free memory automatically.)
    - :func:`Backend.copy` (not that this is mandatory if your backend implementation (in `self._grid`) cannot be
      deep copied using the python copy.deepcopy function) [as of grid2op >= 1.7.1 it is no more
      required. If not implemented, you won't be able to use some of grid2op feature however]
    - :func:`Backend.get_line_status`: the default implementation uses the "get_topo_vect()" and then check
      if buses at both ends of powerline are positive. This is rather slow and can most likely be optimized.
    - :func:`Backend.get_line_flow`: the default implementation will retrieve all powerline information
      at the "origin" side and just return the "a_or" vector. You want to do something smarter here.
    - :func:`Backend._disconnect_line`: has a default slow implementation using "apply_action" that might
      can most likely be optimized in your backend.

    And, if the flag :attr:Backend.shunts_data_available` is set to ``True`` the method :func:`Backend.shunt_info`
    should also be implemented.

    .. note:: Backend also support "shunts" information if the `self.shunts_data_available` flag is set to
        ``True`` in that case, you also need to implement all the relevant shunt information (attributes `n_shunt`,
        `shunt_to_subid`, `name_shunt` and function `shunt_info` and handle the modification of shunts
        bus, active value and reactive value in the "apply_action" function).

    Attributes
    ----------
    detailed_infos_for_cascading_failures: :class:`bool`
        Whether to be verbose when computing a cascading failure.

    thermal_limit_a: :class:`numpy.array`, dtype:float
        Thermal limit of the powerline in amps for each powerline. Thie thermal limit is relevant on only one
        side of the powerline: the same side returned by :func:`Backend.get_line_overflow`

    comp_time: ``float``
        Time to compute the powerflow (might be unset, ie stay at 0.0)

    """
    IS_BK_CONVERTER : bool = False
    
    # action to set me
    my_bk_act_class : "Optional[Type[_BackendAction]]" = None
    _complete_action_class : "Optional[Type[CompleteAction]]" = None

    ERR_INIT_POWERFLOW : str = "Power cannot be computed on the first time step, please check your data."
    ERR_DETACHMENT : str = ("One or more {} were isolated from the grid "
                            "but this is not allowed or not supported (Game Over) (detachment_is_allowed is False), "
                            "check {} {}")
    def __init__(self,
                 detailed_infos_for_cascading_failures:bool=False,
                 can_be_copied:bool=True,
                 **kwargs):
        """
        Initialize an instance of Backend. This does nothing per se. Only the call to :func:`Backend.load_grid`
        should guarantee the backend is properly configured.

        :param detailed_infos_for_cascading_failures: Whether to be detailed (but slow) when computing cascading failures
        :type detailed_infos_for_cascading_failures: :class:`bool`

        """
        GridObjects.__init__(self)

        # the following parameter is used to control the amount of verbosity when computing a cascading failure
        # if it's set to true, it returns all intermediate _grid states. This can slow down the computation!
        self.detailed_infos_for_cascading_failures :bool= (
            detailed_infos_for_cascading_failures
        )
        self.supported_grid_format = ("json", )  # new in 1.9.6
        
        # the power _grid manipulated. One powergrid per backend.
        self._grid : Any = None

        # thermal limit setting, in ampere, at the same "side" of the powerline than self.get_line_overflow
        self.thermal_limit_a : Optional[np.ndarray] = None

        #: for the shunt (only if supported)
        #: for each shunt gives the nominal voltage value at the substation at which it is connected
        #: if this information is not present, then "get_action_to_set" might not behave correctly
        self._sh_vnkv : Optional[np.ndarray] = None  

        self.comp_time : float = 0.0
        self.can_output_theta : bool = False

        # to prevent the use of the same backend instance in different environment.
        self._is_loaded : bool = False

        self._can_be_copied : bool = can_be_copied
        
        self._my_kwargs : Dict[str, Any] = {"detailed_infos_for_cascading_failures": detailed_infos_for_cascading_failures,
                                            "can_be_copied": self._can_be_copied}
        for k, v in kwargs.items():
            self._my_kwargs[k] = v
        
        #: .. versionadded:: 1.10.0
        #:
        #: A flag to indicate whether the :func:`Backend.cannot_handle_more_than_2_busbar`
        #: or the :func:`Backend.cannot_handle_more_than_2_busbar`
        #: has been called when :func:`Backend.load_grid` was called.
        #: Starting from grid2op 1.10.0 this is a requirement (to 
        #: ensure backward compatibility)
        self._missing_two_busbars_support_info: bool = True
        
        #: .. versionadded:: 1.10.0
        #: 
        #: There is a difference between this and the class attribute.
        #: You should not worry about the class attribute of the backend in :func:`Backend.apply_action`
        self.n_busbar_per_sub: int = DEFAULT_N_BUSBAR_PER_SUB

        #: .. versionadded: 1.11.0
        self._missing_detachment_support_info : bool = True
        self.detachment_is_allowed : bool = DEFAULT_ALLOW_DETACHMENT
        
        #: .. versionadded: 1.11.0
        self._load_bus_target : Optional[np.ndarray] = None
        self._gen_bus_target : Optional[np.ndarray] = None
        self._storage_bus_target : Optional[np.ndarray] = None
        self._shunt_bus_target : Optional[np.ndarray] = None
        
        #: .. versionadded: 1.11.0
        #: will be used later on in future grid2op version
        self._prevent_automatic_disconnection: bool = True
        
        #: speed optimization to avoid np.full, which is rather slow
        self._disconnected_during_cf = None
    
        #: speed optimization: avoid to compute some data not used in general
        self._needs_active_bus = False
        
    def can_handle_more_than_2_busbar(self):
        """
        .. versionadded:: 1.10.0
        
        This function should be called once in :func:`Backend.load_grid` if your backend is able
        to handle more than 2 busbars per substation.
        
        If not called, then the `environment` will not be able to use more than 2 busbars per substations.
        
        .. seealso::
            :func:`Backend.cannot_handle_more_than_2_busbar`

        .. note::
            From grid2op 1.10.0 it is preferable that your backend calls one of
            :func:`Backend.can_handle_more_than_2_busbar` or 
            :func:`Backend.cannot_handle_more_than_2_busbar`.
            
            If not, then the environments created with your backend will not be able to 
            "operate" grid with more than 2 busbars per substation. 
            
        .. danger::
            We highly recommend you do not try to override this function. 
            
            At least, at time of writing I can't find any good reason to do so.
        """
        self._missing_two_busbars_support_info = False
        self.n_busbar_per_sub = type(self).n_busbar_per_sub
    
    def cannot_handle_more_than_2_busbar(self):
        """
        .. versionadded:: 1.10.0
        
        This function should be called once in :func:`Backend.load_grid` if your backend is **NOT** able
        to handle more than 2 busbars per substation.
        
        If not called, then the `environment` will not be able to use more than 2 busbars per substations.
        
        .. seealso::
            :func:`Backend.cannot_handle_more_than_2_busbar`

        .. note::
            From grid2op 1.10.0 it is preferable that your backend calls one of
            :func:`Backend.can_handle_more_than_2_busbar` or 
            :func:`Backend.cannot_handle_more_than_2_busbar`.
            
            If not, then the environments created with your backend will not be able to 
            "operate" grid with more than 2 busbars per substation. 
            
        .. danger::
            We highly recommend you do not try to override this function. 
            
            Atleast, at time of writing I can't find any good reason to do so.
        """
        self._missing_two_busbars_support_info = False
        if type(self).n_busbar_per_sub != DEFAULT_N_BUSBAR_PER_SUB:
            warnings.warn("You asked in `make` function to have more than 2 busbar per substation. It is "
                          f"not possible with a backend of type {type(self)}. To "
                          "'fix' this issue, you need to change the implementation of your backend or "
                          "upgrade it to a newer version.")
        self.n_busbar_per_sub = DEFAULT_N_BUSBAR_PER_SUB
        
    def can_handle_detachment(self):
        """
        .. versionadded:: 1.11.0
        
        This function should be called once in :func:`Backend.load_grid` if your backend is able
        to handle the detachment of loads and generators. 
        
        If not called, then the `environment` will not be able to detach loads and generators.
        
        .. seealso::
            :func:`Backend.cannot_handle_detachment`

        .. note::
            From grid2op 1.11.0 it is preferable that your backend calls one of
            :func:`Backend.can_handle_detachment` or 
            :func:`Backend.cannot_handle_detachment`.
            
            If not, then the environments created with your backend will not be able to 
            "operate" the grid with load and generator detached (episode will be terminated
            if this happens).
            
        .. danger::
            We highly recommend you do not try to override this function. 
            At least, at time of writing there is no good reason to do so.
        """
        self._missing_detachment_support_info = False
        self.detachment_is_allowed = type(self).detachment_is_allowed

    def cannot_handle_detachment(self):
        """
        .. versionadded:: 1.11.0
        
        This function should be called once in :func:`Backend.load_grid` if your backend is **NOT** able
        to handle the detachment of loads and generators.
        
        If not called, then the `environment` will not be able to detach loads and generators.
        
        .. seealso::
            :func:`Backend.cannot_handle_detachment`

        .. note::
            From grid2op 1.11.0 it is preferable that your backend calls one of
            :func:`Backend.can_handle_detachment` or 
            :func:`Backend.cannot_handle_detachment`.
            
            If not, then the environments created with your backend will not be able to 
            "operate" grid with load and generator detachment.
            
        .. danger::
            We highly recommend you do not try to override this function. 
            At least, at time of writing there is no good reason to do so.
        """
        self._missing_detachment_support_info = False
        if type(self).detachment_is_allowed != DEFAULT_ALLOW_DETACHMENT:
            warnings.warn("You asked in 'make' function to allow shedding. This is"
                          f"not possible with a backend of type {type(self)}.")
        self.detachment_is_allowed = DEFAULT_ALLOW_DETACHMENT

    def make_complete_path(self,
                           path : Union[os.PathLike, str],
                           filename : Optional[Union[os.PathLike, str]]=None) -> str:
        """Auxiliary function to retrieve the full path of the grid.
        
        It is best used at the beginning of the `load_grid` function of a backend.

        Returns
        -------
        _type_
            _description_

        Raises
        ------
        Grid2OpException
            _description_
        Grid2OpException
            _description_
        """
        if path is None and filename is None:
            raise Grid2OpException(
                "You must provide at least one of path or file to load a powergrid."
            )
        if path is None:
            full_path = filename
        elif filename is None:
            full_path = path
        else:
            full_path = os.path.join(path, filename)
        if not os.path.exists(full_path):
            raise Grid2OpException('There is no powergrid at "{}"'.format(full_path))
        return full_path
        
    @property
    def is_loaded(self) -> bool:
        """Return whether or not this backend has been loaded, that is if `load_grid` has been called or not with this instance."""
        return self._is_loaded

    @is_loaded.setter
    def is_loaded(self, value : bool) -> None:
        if value is True:
            self._is_loaded = True
        else:
            raise BackendError('Impossible to unset the "is_loaded" status.')

    def load_grid_public(self,
                         path : Union[os.PathLike, str],
                         filename : Optional[Union[os.PathLike, str]]=None
                         ) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is called once at the loading of the powergrid.

        .. note::
            As of grid2op 1.11.0 this function is replacing the function :func:`Backend.load_grid` 
            for the "public backend API".
            
            Avoid calling directly the :func:`Backend.load_grid` directly and use this 
            one instead.
        
        """
        # first load the grid for the public part
        self.load_grid(path, filename)
        
        # and finish the initialization with a call to this function
        self._compute_pos_big_topo()
        
        self._load_bus_target = np.empty(self.n_load, dtype=dt_int)
        self._gen_bus_target =  np.empty(self.n_gen, dtype=dt_int)
        self._storage_bus_target = np.empty(self.n_storage, dtype=dt_int)
        if self.shunts_data_available:
            self._shunt_bus_target = np.empty(self.n_shunt, dtype=dt_int)
        
        if self._missing_detachment_support_info:
            self.detachment_is_allowed = DEFAULT_ALLOW_DETACHMENT
            type(self).detachment_is_allowed = DEFAULT_ALLOW_DETACHMENT
            warnings.warn("Your backend implementation has called neither `self.can_handle_detachment()` "
                          "nor `self.cannot_handle_detachment()`. The detachment feature wille not be available")
        if self._missing_two_busbars_support_info:
            self.n_busbar_per_sub = DEFAULT_N_BUSBAR_PER_SUB
            type(self).n_busbar_per_sub = DEFAULT_N_BUSBAR_PER_SUB
            warnings.warn("Your backend implementation has called neither `self.can_handle_more_than_2_busbar()` "
                          f"nor `self.cannot_handle_more_than_2_busbar()`. Setting at most {DEFAULT_N_BUSBAR_PER_SUB} "
                          "(default) independant busbars per substation.")
        
    @abstractmethod
    def load_grid(self,
                  path : Union[os.PathLike, str],
                  filename : Optional[Union[os.PathLike, str]]=None) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is called once at the loading of the powergrid.

        Load the powergrid.
        
        It should first define self._grid.

        And then fill all the helpers used by the backend eg. all the attributes of :class:`Space.GridObjects`.

        After a the call to :func:`Backend.load_grid` has been performed, the backend should be in such a state where
        the :class:`grid2op.Space.GridObjects` is properly set up. See the description of
        :class:`grid2op.Space.GridObjects` to know which attributes should be set here and which should not.

        :param path: the path to find the powergrid
        :type path: :class:`string`

        :param filename: the filename of the powergrid
        :type filename: :class:`string`, optional

        :return: ``None``
        """
        pass

    def apply_action_public(self, backend_action: Union["_BackendAction", None]) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        .. note::
            As of grid2op 1.11.0 this function is replacing the function :func:`Backend.apply_action` 
            for the "public backend API".
            
            Avoid calling directly the :func:`Backend.apply_action` directly and use this 
            one instead.
        
        """
        if backend_action is None:
            return
        
        # "compile" the grid2op backend action
        (
            active_bus,
            (prod_p, prod_v, load_p, load_q, storage),
            topo__,
            shunts__,
        ) = backend_action()
                
        # store the states
        loads_bus = backend_action.get_loads_bus()
        self._load_bus_target.flags.writeable = True
        self._load_bus_target[loads_bus.changed] = loads_bus.values[loads_bus.changed]
        self._load_bus_target.flags.writeable = False
        
        gens_bus = backend_action.get_gens_bus()
        self._gen_bus_target.flags.writeable = True
        self._gen_bus_target[gens_bus.changed] = gens_bus.values[gens_bus.changed]
        self._gen_bus_target.flags.writeable = False
        
        stos_bus = backend_action.get_storages_bus()
        self._storage_bus_target.flags.writeable = True
        self._storage_bus_target[stos_bus.changed] = stos_bus.values[stos_bus.changed]
        self._storage_bus_target.flags.writeable = False
        
        if type(self).shunts_data_available:
            shunts_bus = backend_action.shunt_bus
            self._shunt_bus_target.flags.writeable = True
            self._shunt_bus_target[shunts_bus.changed] = shunts_bus.values[shunts_bus.changed]
            self._shunt_bus_target.flags.writeable = False
        return self.apply_action(backend_action)
        
    def update_bus_target_after_pf(self, loads_bus, gens_bus, stos_bus, shunt_bus=None):
        self._load_bus_target.flags.writeable = True
        self._load_bus_target[:] = loads_bus
        self._load_bus_target.flags.writeable = False
        self._gen_bus_target.flags.writeable = True
        self._gen_bus_target[:] = gens_bus
        self._gen_bus_target.flags.writeable = False
        self._storage_bus_target.flags.writeable = True
        self._storage_bus_target[:] = stos_bus
        self._storage_bus_target.flags.writeable = False
        if type(self).shunts_data_available and shunt_bus is not None:
            self._shunt_bus_target.flags.writeable = True
            self._shunt_bus_target[:] = shunt_bus
            self._shunt_bus_target.flags.writeable = False
        
    def handle_grid2op_compat(self):
        """This function will resize the _load_bus_target, _gen_bus_target and _storage_bus_target
        to match the new size after compatibility mode.
        """
        cls = type(self)
        self._load_bus_target.flags.writeable = True
        self._load_bus_target.resize(cls.n_load)
        self._load_bus_target.flags.writeable = False
        self._gen_bus_target.flags.writeable = True
        self._gen_bus_target.resize(cls.n_gen)
        self._gen_bus_target.flags.writeable = False
        self._storage_bus_target.flags.writeable = True
        self._storage_bus_target.resize(cls.n_storage, refcheck=False)
        self._storage_bus_target.flags.writeable = False
        if cls.shunts_data_available:
            self._shunt_bus_target.flags.writeable = True
            self._shunt_bus_target.resize(cls.n_shunt)
            self._shunt_bus_target.flags.writeable = False
            
        
    @abstractmethod
    def apply_action(self, backend_action: "_BackendAction") -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Don't attempt to apply an action directly to a backend. This function will modify
            the powergrid state given the action in input.

            This is one of the core function if you want to code a backend.

        .. warning::
            As of grid2op 1.11.0 this function is not part of the public API and is not called directly
            by the environment. This is called by the function :func:`Backend.apply_action_public`.
            
            From this grid2Op version onward, the input parameters `backend_action` is always not None.
            Before that, it could be None.

        Modify the powergrid with the action given by an agent or by the environment.
        For the L2RPN project, this action is mainly for topology if it has been sent by the agent.
        Or it can also affect production and loads, if the action is made by the environment.

        :param backendAction: the action to be implemented on the powergrid.
        :type action: :class:`grid2op.Action._backendAction._BackendAction`

        :return: ``None``
        """
        pass

    @abstractmethod
    def runpf(self, is_dc : bool=False) -> Tuple[bool, Union[Exception, None]]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is called by :func:`Backend.next_grid_state` (that computes some kind of
            cascading failures).

            This is one of the core function if you want to code a backend. It will carry out
            a powerflow.


        Run a power flow on the underlying _grid.
        Powerflow can be AC (is_dc = False) or DC (is_dc = True)

        :param is_dc: is the powerflow run in DC or in AC
        :type is_dc: :class:`bool`

        :return: ``True`` if it has converged, or false otherwise. In case of non convergence, no flows can be inspected on
          the _grid.
        :rtype: :class:`bool`

        :return: an exception in case of divergence (or none if no particular info are available)
        :rtype: `Exception`
        """
        pass

    @abstractmethod
    def get_topo_vect(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.topo_vect`

        Get the topology vector from the :attr:`Backend._grid`.
        
        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
        
        The topology vector defines, for each object, on which bus it is connected.
        It returns -1 if the object is not connected.

        It is a vector with as much elements (productions, loads and lines extremity, storage) as there are in the powergrid.

        For each elements, it gives on which bus it is connected in its substation (after the solver has ran)

        For example, if the first element of this vector is the load of id 1, then if `res[0] = 2` it means that the
        load of id 1 is connected to the second bus of its substation.

        You can check which object of the powerlines is represented by each component of this vector by looking at the
        `*_pos_topo_vect` (*eg.* :attr:`grid2op.Space.GridObjects.load_pos_topo_vect`) vectors.
        For each elements it gives its position in this vector.

        As any function of the backend, it is not advised to use it directly. You can get this information in the
        :attr:`grid2op.Observation.Observation.topo_vect` instead.

        Returns
        --------

        res: ``numpy.ndarray`` dtype: ``int``
            An array saying to which bus the object is connected.

        """
        pass

    @abstractmethod
    def generators_info(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.gen_p`,
            :attr:`grid2op.Observation.BaseObservation.gen_q` and
            :attr:`grid2op.Observation.BaseObservation.gen_v` instead.

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        This method is used to retrieve information about the generators (active, reactive production
        and voltage magnitude of the bus to which it is connected).
        
        .. note:: 
            The values returned here are the values AFTER the powerflow has been computed and not 
            the target values.

        Returns
        -------
        prod_p ``numpy.ndarray``
            The active power production for each generator (in MW)
        prod_q ``numpy.ndarray``
            The reactive power production for each generator (in MVAr)
        prod_v ``numpy.ndarray``
            The voltage magnitude of the bus to which each generators is connected (in kV)
        """
        pass

    @abstractmethod
    def loads_info(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.load_p`,
            :attr:`grid2op.Observation.BaseObservation.load_q` and
            :attr:`grid2op.Observation.BaseObservation.load_v` instead.

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        This method is used to retrieve information about the loads (active, reactive consumption
        and voltage magnitude of the bus to which it is connected).

        .. note:: 
            The values returned here are the values AFTER the powerflow has been computed and not 
            the target values.
            
        Returns
        -------
        load_p ``numpy.ndarray``
            The active power consumption for each load (in MW)
        load_q ``numpy.ndarray``
            The reactive power consumption for each load (in MVAr)
        load_v ``numpy.ndarray``
            The voltage magnitude of the bus to which each load is connected (in kV)
        """
        pass

    @abstractmethod
    def lines_or_info(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.p_or`,
            :attr:`grid2op.Observation.BaseObservation.q_or`,
            :attr:`grid2op.Observation.BaseObservation.a_or` and,
            :attr:`grid2op.Observation.BaseObservation.v_or` instead

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        It returns the information extracted from the _grid at the origin side of each powerline.

        For assumption about the order of the powerline flows return in this vector, see the help of the
        :func:`Backend.get_line_status` method.

        Returns
        -------
        p_or ``numpy.ndarray``
            the origin active power flowing on the lines (in MW)
        q_or ``numpy.ndarray``
            the origin reactive power flowing on the lines (in MVAr)
        v_or ``numpy.ndarray``
            the voltage magnitude at the origin of each powerlines (in kV)
        a_or ``numpy.ndarray``
            the current flow at the origin of each powerlines (in A)
        """
        pass

    @abstractmethod
    def lines_ex_info(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.p_ex`,
            :attr:`grid2op.Observation.BaseObservation.q_ex`,
            :attr:`grid2op.Observation.BaseObservation.a_ex` and,
            :attr:`grid2op.Observation.BaseObservation.v_ex` instead

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        It returns the information extracted from the _grid at the extremity side of each powerline.

        For assumption about the order of the powerline flows return in this vector, see the help of the
        :func:`Backend.get_line_status` method.

        Returns
        -------
        p_ex ``numpy.ndarray``
            the extremity active power flowing on the lines (in MW)
        q_ex ``numpy.ndarray``
            the extremity reactive power flowing on the lines (in MVAr)
        v_ex ``numpy.ndarray``
            the voltage magnitude at the extremity of each powerlines (in kV)
        a_ex ``numpy.ndarray``
            the current flow at the extremity of each powerlines (in A)
        """
        pass

    def close(self) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is called by `env.close()` do not attempt to use it otherwise.

        This function is called when the environment is over.
        After calling this function, the backend might not behave properly, and in any case should not be used before
        another call to :func:`Backend.load_grid` is performed

        """
        pass

    def reset_public(self,
                     path : Union[os.PathLike, str],
                     grid_filename : Optional[Union[os.PathLike, str]]=None) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is done in the `env.reset()` method and should be performed otherwise.
            
        .. note::
            As of grid2op 1.11.0 this function is replacing the function :func:`Backend.reset` 
            for the "public backend API".
            
            Avoid calling directly the :func:`Backend.reset` directly and use this 
            one instead.
        """
        # reset the self._grid and others
        self.reset(path, grid_filename)
        
        # reset the other attributes
        self.comp_time = 0.0
        self.update_bus_target_after_pf(-1, -1, -1)
        
    def reset(self,
              path : Union[os.PathLike, str],
              grid_filename : Optional[Union[os.PathLike, str]]=None) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is done in the `env.reset()` method and should be performed otherwise.

        .. warning::
            As of grid2op 1.11.0 this function is not part of the public API and is not called directly
            by the environment. This is called by the function :func:`Backend.reset_public`

        Reload the power grid.
        For backwards compatibility this method calls `Backend.load_grid`.
        But it is encouraged to overload it in the subclasses.
        """
        self.load_grid(path, filename=grid_filename)

    def copy_public(self) -> Self:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\
        
        This function returns a copy of the backend.
            
        .. note::
            As of grid2op 1.11.0 this function is replacing the function :func:`Backend.copy` 
            for the "public backend API".
            
            Avoid calling directly the :func:`Backend.copy` directly and use this 
            one instead.
            
        """
        
        if not self._can_be_copied:
            raise BaseException("This backend cannot be copied")
        
        # copy all the inherited attribute(s) (including self._grid)
        res = self.copy()
        
        # if it's set to true, it returns all intermediate _grid states. This can slow down the computation!
        res.detailed_infos_for_cascading_failures = self.detailed_infos_for_cascading_failures
        res.supported_grid_format = copy.deepcopy(self.supported_grid_format)
        
        # the power _grid manipulated. One powergrid per backend.
        # self._grid : Any = None  # should be handled in self.copy() 

        # thermal limit setting, in ampere, at the same "side" of the powerline than self.get_line_overflow
        res.thermal_limit_a = copy.deepcopy(self.thermal_limit_a)

        # for the shunt (only if supported)
        res._sh_vnkv = copy.deepcopy(self._sh_vnkv)

        res.comp_time = copy.deepcopy(self.comp_time)
        res.can_output_theta = copy.deepcopy(self.comp_time)

        # to prevent the use of the same backend instance in different environment.
        res._is_loaded = copy.deepcopy(self.comp_time)

        res._can_be_copied = copy.deepcopy(self._can_be_copied)
        
        res._my_kwargs = {"detailed_infos_for_cascading_failures": self.detailed_infos_for_cascading_failures,
                          "can_be_copied": self._can_be_copied}
        for k, v in self._my_kwargs.items():
            res._my_kwargs[k] = v
            
        res._missing_two_busbars_support_info = copy.deepcopy(self._missing_two_busbars_support_info)
        res.n_busbar_per_sub = copy.deepcopy(self.n_busbar_per_sub)
        res._missing_detachment_support_info = copy.deepcopy(self._missing_detachment_support_info)
        res.detachment_is_allowed = copy.deepcopy(self.detachment_is_allowed)
        res._load_bus_target = copy.deepcopy(self._load_bus_target)
        res._gen_bus_target = copy.deepcopy(self._gen_bus_target)
        res._storage_bus_target = copy.deepcopy(self._storage_bus_target)
        res._shunt_bus_target = copy.deepcopy(self._shunt_bus_target)
        res._prevent_automatic_disconnection = copy.deepcopy(self._prevent_automatic_disconnection)
        res._needs_active_bus = self._needs_active_bus
        res._disconnected_during_cf = copy.deepcopy(self._disconnected_during_cf)
        return res
    
    def copy(self) -> Self:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        .. note::
            As of grid2op 1.7.1 you it is not mandatory to implement this function
            when creating a backend.
            
            If it is not available, then grid2op will automatically
            deactivate the forecast capability and will not use the "backend.copy()"
            function.
            
            When this function is not implement, you will not be able to use (for 
            example) :func:`grid2op.Observation.BaseObservation.simulate` nor
            the :class:`grid2op.simulator.Simulator` for example.

        .. warning::
            As of grid2op 1.11.0 this function is not part of the public API and is not called directly
            by the environment. This is called by the function :func:`Backend.copy_public`
            
        Performs a deep copy of the "attributed" of the inherited class, including the `self._grid`

        In the default implementation we explicitly called the deepcopy operator on `self._grid` to make the
        error message more explicit in case there is a problem with this part.

        The implementation is **equivalent** to:

        .. code-block:: python

            def copy(self):
                return copy.deepcopy(self)

        :return: An instance of Backend equal to :attr:`self`, but deep copied.
        :rtype: :class:`Backend`
        """
        if not self._can_be_copied:
            raise BackendError("This backend cannot be copied.")

        start_grid = self._grid
        self._grid = None
        try:
            res = copy.deepcopy(self)
            res.__class__ = type(self)  # somehow deepcopy forget the init class... weird
            res._grid = copy.deepcopy(start_grid)
        finally:
            self._grid = start_grid
            res._is_loaded = False  # i can reload a copy of an environment
        return res

    def save_file(self, full_path: Union[os.PathLike, str]) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        Save the current power _grid in a human readable format supported by the backend.
        The format is not modified by this wrapper.

        This function is not mandatory, and if implemented, it is used only as a debugging purpose.

        :param full_path: the full path (path + file name + extension) where *self._grid* is stored.
        :type full_path: :class:`string`

        :return: ``None``
        """
        raise RuntimeError("Class {} does not allow for saving file.".format(self))

    def get_line_status(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.line_status` instead

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        Return the status of each lines (connected : True / disconnected: False )

        It is assume that the order of the powerline is fixed: if the status of powerline "l1" is put at the 42nd element
        of the return vector, then it should always be set at the 42nd element.

        It is also assumed that all the other methods of the backend that allows to retrieve informations on the powerlines
        also respect the same convention, and consistent with one another.
        For example, if powerline "l1" is the 42nd second of the vector returned by :func:`Backend.get_line_status` then information
        about it's flow will be at position *42* of the vector returned by :func:`Backend.get_line_flow` for example.

        :return: an array with the line status of each powerline
        :rtype: np.array, dtype:bool
        """
        cls = type(self)
        topo_vect = self.get_topo_vect()
        return ((topo_vect[cls.line_or_pos_topo_vect] >= 0) & 
                (topo_vect[cls.line_ex_pos_topo_vect] >= 0))

    def get_line_flow(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.a_or` or
            :attr:`grid2op.Observation.BaseObservation.a_ex` for example

        Return the current flow in each lines of the powergrid. Only one value per powerline is returned.

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        If the AC mod is used, this shall return the current flow on the end of the powerline where there is a protection.
        For example, if there is a protection on "origin side" of powerline "l2" then this method shall return the current
        flow of at the "origin side" of powerline l2.

        Note that in general, there is no loss of generality in supposing all protections are set on the "origin side" of
        the powerline. So this method will return all origin line flows.
        It is also possible, for a specific application, to return the maximum current flow between both ends of a power
        _grid for more complex scenario.

        For assumption about the order of the powerline flows return in this vector, see the help of the
        :func:`Backend.get_line_status` method.

        :return: an array with the line flows of each powerline
        :rtype: np.array, dtype:float
        """
        p_or, q_or, v_or, a_or = self.lines_or_info()
        return a_or

    def get_line_flow_ex(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.a_ex`

        Return the current flow at the "extremity side" of each powerline, the counterpart
        of :func:`Backend.get_line_flow` for the protections placed on the "ex" side.

        .. versionadded:: 1.13.0

        .. note::
            It is called after the solver has been ran, only in case of success (convergence),
            and only if at least one protection is placed on the "ex" side of a powerline.

        :return: an array with the current flow at the extremity side of each powerline
        :rtype: np.array, dtype:float
        """
        p_ex, q_ex, v_ex, a_ex = self.lines_ex_info()
        return a_ex

    def get_line_flows_both_sides(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        Return the current flows at both sides of each powerline: `(a_or, a_ex)`, as seen by
        the protections. By default it relies on :func:`Backend.get_line_flow` and
        :func:`Backend.get_line_flow_ex`.

        .. versionadded:: 1.13.0
        """
        return self.get_line_flow(), self.get_line_flow_ex()

    def set_thermal_limit(self, limits : Union[np.ndarray, Dict[str, float]]) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            You can set the thermal limit directly in the environment.

        .. deprecated:: 1.13.0
            The limits of the powerlines are now the ones of the protections, owned by the environment (see
            :mod:`grid2op.Environment.protection`). Once the backend has exposed its thermal limits
            (:attr:`Backend.thermal_limit_a`, set when the grid is loaded) this function does nothing (and
            warns). It is only effective while :attr:`Backend.thermal_limit_a` is not set yet, so that a backend
            can still use it in its `load_grid` implementation.

        This function is used as a convenience function to set the thermal limits :attr:`Backend.thermal_limit_a`
        in amperes.

        It can be used at the beginning of an episode if the thermal limit are not present in the original data files
        or alternatively if the thermal limits depends on the period of the year (one in winter and one in summer
        for example).

        Parameters
        ----------
        limits: ``object``
            It can be understood differently according to its type:

            - If it's a ``numpy.ndarray``, then it is assumed the thermal limits are given in amperes in the same order
              as the powerlines computed in the backend. In that case it modifies all the thermal limits of all
              the powerlines at once.
            - If it's a ``dict`` it must have:

              - as key the powerline names (not all names are mandatory, in that case only the powerlines with the name
                in this dictionnary will be modified)
              - as value the new thermal limit (should be a strictly positive float).
            
            In all cases, limits are expected to be given in A (not in kA)

        """
        if self.thermal_limit_a is not None:
            warnings.warn("`backend.set_thermal_limit` does nothing (since grid2op 1.13.0) once the backend has "
                          "loaded its grid: the limits are the ones of the protections of the environment "
                          "(see `env.set_protections` or, for the legacy protections, `env.set_thermal_limit`).",
                          DeprecationWarning, stacklevel=2)
            return
        if isinstance(limits, np.ndarray):
            if limits.shape[0] == self.n_line:
                self.thermal_limit_a = 1.0 * limits.astype(dt_float)
        elif isinstance(limits, dict):
            for el in limits.keys():
                if el not in self.name_line:
                    raise BackendError(
                        'You asked to modify the thermal limit of powerline named "{}" that is not '
                        "on the grid. Names of powerlines are {}".format(
                            el, self.name_line
                        )
                    )
            for i, el in self.name_line:
                if el in limits:
                    try:
                        tmp = dt_float(limits[el])
                    except Exception as exc_:
                        raise BackendError(
                            'Impossible to convert data ({}) for powerline named "{}" into float '
                            "values".format(limits[el], el)
                        ) from exc_
                    if tmp <= 0:
                        raise BackendError(
                            'New thermal limit for powerlines "{}" is not positive ({})'
                            "".format(el, tmp)
                        )
                    self.thermal_limit_a[i] = tmp

    def update_thermal_limit_from_vect(self, thermal_limit_a : np.ndarray) -> None:
        """
        .. deprecated:: 1.13.0
            Does nothing: the limits of the powerlines are the ones of the protections, owned by the
            environment (see :mod:`grid2op.Environment.protection`).
        """
        pass
    
    def update_thermal_limit(self, env : "BaseEnv") -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is done in a call to `env.step` in case of DLR for example.

            If you don't want this feature, do not implement it.

        .. deprecated:: 1.13.0
            It is no longer called by the environment: dynamic line rating is removed from the backend. It
            belongs to the protections (a protection with its own logic, for example computing the temperature
            of the cable from the current and the weather), see :mod:`grid2op.Environment.protection`.

        Update the new thermal limit in case of DLR for example.

        By default it does nothing.

        Depending on the operational strategy, it is also possible to implement some
        `Dynamic Line Rating <https://en.wikipedia.org/wiki/Dynamic_line_rating_for_electric_utilities>`_ (DLR)
        strategies.
        In this case, this function will give the thermal limit for a given time step provided the flows and the
        weather condition are accessible by the backend. Our methodology doesn't make any assumption on the method
        used to get these thermal limits.

        Parameters
        ----------
        env: :class:`grid2op.Environment.Environment`
            The environment used to compute the thermal limit

        """
        pass

    def get_thermal_limit(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Retrieve the thermal limit directly from the environment instead (with a call
            to :func:`grid2op.Environment.BaseEnc.get_thermal_limit` for example)

        .. deprecated:: 1.13.0
            It gives the limits exposed by the backend when the grid is loaded (used to build the legacy
            protections), not the limits used by the environment (the ones of its protections).

        Gives the thermal limit (in amps) for each powerline of the _grid. Only one value per powerline is returned.

        It is assumed that both :func:`Backend.get_line_flow` and *_get_thermal_limit* gives the value of the same
        end of the powerline.

        See the help of *_get_line_flow* for a more detailed description of this problem.

        For assumption about the order of the powerline flows return in this vector, see the help of the
        :func:`Backend.get_line_status` method.

        :return: An array giving the thermal limit of the powerlines (in A).
        :rtype: np.array, dtype:float
        """
        return self.thermal_limit_a

    def get_relative_flow(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.rho`

        .. deprecated:: 1.13.0
            Not used by the environment anymore: `rho` is computed from the limits of the reference
            protections (see :mod:`grid2op.Environment.protection`).

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        This method return the relative flows, *eg.* the current flow divided by the thermal limits. It has a pretty
        straightforward default implementation, but it can be overriden for example for transformer if the limits are
        on the lower voltage side or on the upper voltage level.

        Returns
        -------
        res: ``numpy.ndarray``, dtype: float
            The relative flow in each powerlines of the grid.
        """
        num_ = self.get_line_flow()
        denom_ = self.get_thermal_limit()
        res = np.divide(num_, denom_)
        return res

    def get_line_overflow(self) -> np.ndarray:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.rho` and
            check whether or not the flow is higher tha 1. or have a look at
            :attr:`grid2op.Observation.BaseObservation.timestep_overflow` and check the
            non zero index.

        .. deprecated:: 1.13.0
            Not used by the environment anymore: overflows are computed from the limits of the reference
            protections (see :mod:`grid2op.Environment.protection`).

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        Prefer using the attribute of the :class:`grid2op.Observation.BaseObservation`

        faster accessor to the line that are on overflow.

        For assumption about the order of the powerline flows return in this vector, see the help of the
        :func:`Backend.get_line_status` method.

        :return: An array saying if a powerline is overflow or not
        :rtype: np.array, dtype:bool
        """
        th_lim = self.get_thermal_limit()
        flow = self.get_line_flow()
        return flow > th_lim

    def shunt_info(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        This method is optional. If implemented, it should return the proper information about the shunt in the
        powergrid.

        If not implemented it returns empty list.

        Note that if there are shunt on the powergrid, it is recommended that this method should be implemented before
        calling :func:`Backend.check_kirchhoff`.

        If this method is implemented AND :func:`Backend.check_kirchhoff` is called, the method
        :func:`Backend.sub_from_bus_id` should also be implemented preferably.

        Returns
        -------
        shunt_p: ``numpy.ndarray``
            For each shunt, the active power it withdraw at the bus to which it is connected (in MW)
        shunt_q: ``numpy.ndarray``
            For each shunt, the reactive power it withdraw at the bus to which it is connected (in MVAr)
        shunt_v: ``numpy.ndarray``
            For each shunt, the voltage magnitude of the bus to which it is connected (in kV)
        shunt_bus: ``numpy.ndarray``
            For each shunt, the bus id to which it is connected.
        """
        return [], [], [], []

    def get_theta(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        .. note::
            It is called after the solver has been ran, only in case of success (convergence).
            
        Notes
        -----
        Don't forget to set the flag :attr:`Backend.can_output_theta` to ``True`` in the
        :func:`Bakcend.load_grid` if you support this feature.

        Returns
        -------
        line_or_theta: ``numpy.ndarray``
            For each origin side of powerline, gives the voltage angle (in deg) of the bus to
            which each "origin" side is connected
        line_ex_theta: ``numpy.ndarray``
            For each extremity side of powerline, gives the voltage angle (in deg) of the bus to
            which each "ext" side is connected
        load_theta: ``numpy.ndarray``
            Gives the voltage angle to the bus at which each load is connected (in deg) of the bus to
            which each load is connected
        gen_theta: ``numpy.ndarray``
            Gives the voltage angle to the bus at which each generator is connected (in deg) of the bus to
            which each generator is connected
        storage_theta: ``numpy.ndarray``
            Gives the voltage angle to the bus at which each storage unit is connected  (in deg) of the bus to
            which each storage unit is connected
        """
        raise NotImplementedError(
            "Your backend does not support the retrieval of the voltage angle theta."
        )

    def sub_from_bus_id(self, bus_id : int) -> int:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\


        Optional method that allows to get the substation if the bus id is provided.

        Parameters
        ----------
        bus_id: ``int``
            The id of the bus where you want to know to which substation it belongs

        Returns
        -------
            The substation to which an object connected to bus with id `bus_id` is connected to.

        """
        raise BackendError(
            "This backend doesn't allow to get the substation from the bus id."
        )

    def _disconnect_line(self, id_ : int) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using the action space to disconnect a powerline.


        Disconnect the line of id "id\\_ " in the backend.
        In this scenario, the *id\\_* of a powerline is its position (counted starting from O) in the vector returned by
        :func:`Backend.get_line_status` or :func:`Backend.get_line_flow` for example.
        For example, if the current flow on powerline "l1" is the 42nd element of the vector returned by
        :func:`Backend.get_line_flow`
        then :func:`Backend._disconnect_line(42)` will disconnect this same powerline "l1".

        For assumption about the order of the powerline flows return in this vector, see the help of the
        :func:`Backend.get_line_status` method.

        :param id_: id of the powerline to be disconnected
        :type id_: int

        """
        my_cls = type(self)
        action = my_cls._complete_action_class()  # pylint: disable=not-callable
        action.update({"set_line_status": [(id_, -1)]})  
        bk_act = my_cls.my_bk_act_class()  # pylint: disable=not-callable
        bk_act += action
        self.apply_action_public(bk_act)

    def _runpf_with_diverging_exception(self, is_dc : bool) -> Optional[Exception]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\


        Computes a power flow on the _grid and raises an exception in case of diverging power flow, or any other
        exception that can be thrown by the backend.

        :param is_dc: mode of the power flow. If *is_dc* is True, then the powerlow is run using the DC
                      approximation otherwise it uses the AC powerflow.
        :type is_dc: bool

        Raises
        ------
        exc_: :class:`grid2op.Exceptions.DivergingPowerflow`
            In case of divergence of the powerflow

        """
        conv = False
        exc_me = None
        cls = type(self)
        try:
            conv, exc_me = self.runpf(is_dc=is_dc)  # run powerflow
            
            if not conv:
                if exc_me is not None:
                    raise exc_me
                raise BackendError("Divergence of the powerflow without further information.")
            
            # Check if loads/gens have been detached and if this is allowed, otherwise raise an error
            # .. versionadded:: 1.11.0
            topo_vect = self.get_topo_vect()            
            load_buses = topo_vect[cls.load_pos_topo_vect]
            load_disco = (load_buses == -1)
            if not cls.detachment_is_allowed and load_disco.any():
                raise BackendError(cls.ERR_DETACHMENT.format("loads", "loads", load_disco.nonzero()[0]))

            gen_buses = topo_vect[cls.gen_pos_topo_vect]
            gen_disco = (gen_buses == -1)
            if not cls.detachment_is_allowed and gen_disco.any():
                raise BackendError(cls.ERR_DETACHMENT.format("gens", "gens", gen_disco.nonzero()[0]))
            
            if cls.n_storage > 0:
                storage_buses = topo_vect[cls.storage_pos_topo_vect]
                storage_p, *_ = self.storages_info()
                storage_p_withpower = np.abs(storage_p) >= 1e-6
                sto_maybe_error = (storage_buses == -1) & storage_p_withpower
                if not cls.detachment_is_allowed and sto_maybe_error.any():
                    raise BackendError((cls.ERR_DETACHMENT.format("storages", "storages", sto_maybe_error.nonzero()[0]) + 
                                        " NB storage units are allowed to be disconnected even if "
                                        "`detachment_is_allowed` is False but only if the don't produce / absorb active power."))
            else:
                sto_maybe_error = None
                
            # additional check: if the backend detach some things incorrectly
            if cls.detachment_is_allowed:
                # if the backend automatically disconnect things, I need to catch them
                # with grid2op 1.11.0 it is not feasible
                self._catch_automatic_disconnection(load_disco, gen_disco, sto_maybe_error)
                    
        except Grid2OpException as exc_:
            exc_me = exc_
            
        if not conv and exc_me is None:
            exc_me = BackendError(
                f"GAME OVER: {exc_me}"
            )
        return exc_me

    def _catch_automatic_disconnection(self,
                                       load_disco: np.ndarray,
                                       gen_disco: np.ndarray,
                                       sto_maybe_error: Optional[np.ndarray]):
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        This function "automatically" detects if elements have been disconnected (bus -1 in the results table but bus > 0 in 
        the target table). If that is the case, it is expected that (provided that 
        :attr:`Backend._prevent_automatic_disconnection` is ``True`` - default) the backend raises a BackendError exception.
        
        Args:
            load_disco (np.ndarray): _description_
            gen_disco (np.ndarray): _description_
            sto_maybe_error (Optional[np.ndarray]): _description_
            
        """
        if not self._prevent_automatic_disconnection:
            # in this case, the backend is allowed to disconnect some things
            return
        
        cls = type(self)
        if ((self._load_bus_target != -1) & load_disco).any():
            issue = (self._load_bus_target != -1) & load_disco
            raise BackendError(f"Your backend apparently disconnected load(s) id {issue.nonzero()[0]}, "
                                f"named {cls.name_load[issue.nonzero()[0]]}")
        if ((self._gen_bus_target != -1) & gen_disco).any():
            issue = (self._gen_bus_target != -1) & gen_disco
            raise BackendError(f"Your backend apparently disconnected gens(s) id {issue.nonzero()[0]}, "
                                f"named {cls.name_gen[issue.nonzero()[0]]}")
        
        if cls.shunts_data_available:
            *_, shunt_buses = self.shunt_info()
            if ((self._shunt_bus_target != -1) & (shunt_buses == -1)).any():
                issue = (self._shunt_bus_target != -1) & (shunt_buses == -1)
                raise BackendError(f"Your backend apparently disconnected shunt(s) id {issue.nonzero()[0]}, "
                                    f"named {cls.name_shunt[issue.nonzero()[0]]}")
        
        if cls.n_storage > 0:
            if ((self._storage_bus_target != -1) & sto_maybe_error).any():
                issue = (self._storage_bus_target != -1) & (sto_maybe_error)
                raise BackendError(f"Your backend apparently disconnected stprage unit(s) id {issue.nonzero()[0]}, "
                                    f"named {cls.name_storage[issue.nonzero()[0]]}")
                
    def next_grid_state(self,
                        env: "BaseEnv",
                        is_dc: Optional[bool]=False):
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is called by `env.step`

        This method is called by the environment to compute the next\\_grid\\_states.
        It allows to compute the powerline and approximate the "cascading failures" if there are some overflows.

        Attributes
        ----------
        env: :class:`grid2op.Environment.Environment`
            the environment in which the powerflow is ran.

        is_dc: ``bool``
            mode of power flow (AC : False, DC: is_dc is True)

        Returns
        --------
        disconnected_during_cf: ``numpy.ndarray``, dtype=bool
            For each powerlines, it returns ``True`` if the powerline has been disconnected due to a cascading failure
            or ``False`` otherwise.

        infos: ``list``
            If :attr:`Backend.detailed_infos_for_cascading_failures` is ``True`` then it returns the different
            state computed by the powerflow (can drastically slow down this function, as it requires
            deep copy of backend object). Otherwise the list is always empty.

        """
        infos = []
        self._disconnected_during_cf[:] = -1
        conv_ = self._runpf_with_diverging_exception(is_dc)
        if env._no_overflow_disconnection or env._called_from_reset or conv_ is not None:
            # protections are globally deactivated, or this is the initial state of the grid
            # (step performed by `env.reset`): no protection can act
            return self._disconnected_during_cf, infos, conv_

        # the environment disconnect some powerlines
        # protections, see grid2op.Environment.protection
        prot_cfg = env._protection_config
        prot_state = env._protection_state
        prot_state.sync_in_service(prot_cfg)
        # working copy of the counters: at most one increment per protection per step
        protection_counter = 1 * prot_state.counter
        counter_increased = np.zeros_like(protection_counter, dtype=dt_bool)
        n_line = type(self).n_line
        iter_num = 0
        while True:
            # simulate the cascading failure
            a_or = self.get_line_flow()
            a_ex = self.get_line_flow_ex() if prot_cfg.has_ex_side else None
            lines_status = self.get_line_status()
            engaged = compute_engaged(prot_cfg, a_or, a_ex, env._protection_threshold, lines_status)
            to_disc = cascade_iteration(prot_cfg,
                                        protection_counter,
                                        counter_increased,
                                        engaged,
                                        n_line,
                                        protections_disabled=env._no_overflow_disconnection)
            to_disc &= lines_status

            # disconnect the current power lines
            if to_disc[lines_status].any() == 0:
                # no powerlines have been disconnected at this time step, 
                # i stop the computation there
                break
            self._disconnected_during_cf[to_disc] = iter_num
            
            # perform the disconnection action
            for i, el in enumerate(to_disc):
                if el:
                    self._disconnect_line(i)

            # start a powerflow on this new state
            conv_ = self._runpf_with_diverging_exception(is_dc)
            if self.detailed_infos_for_cascading_failures:
                infos.append(self.copy())

            if conv_ is not None:
                break
            iter_num += 1
        return self._disconnected_during_cf, infos, conv_

    def storages_info(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            Prefer using :attr:`grid2op.Observation.BaseObservation.storage_power` instead.

        This method is used to retrieve information about the storage units (active, reactive consumption
        and voltage magnitude of the bus to which it is connected).

        Returns
        -------
        storage_p ``numpy.ndarray``
            The active power consumption for each load (in MW)
        storage_q ``numpy.ndarray``
            The reactive power consumption for each load (in MVAr)
        storage_v ``numpy.ndarray``
            The voltage magnitude of the bus to which each load is connected (in kV)
        """
        if self.n_storage > 0:
            raise BackendError(
                "storages_info method is not implemented yet there is batteries on the grid."
            )
        empty_ = np.array([])
        return empty_, empty_, empty_

    def storage_deact_for_backward_comaptibility(self) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        This function is called under a very specific condition: an old environment has been loaded that
        do not take into account the storage units, even though they were possibly some modeled by the backend.

        This function is supposed to "remove" from the backend any reference to the storage units.

        Overloading this function is not necessary (when developing a new backend). If it is not overloaded however,
        some "backward compatibility" (for grid2op <= 1.4.0) might not be working properly depending on
        your backend.
        """
        pass

    def check_kirchoff(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        .. versionchanged:: 1.11.0
            Deprecated in favor of :attr:`Backend.check_kirchhoff` (no typo in the name this time)
            
        """
        warnings.warn(message="please use backend.check_kirchhoff() instead", category=DeprecationWarning)
        return self.check_kirchhoff()

    def check_kirchhoff(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        .. versionadded:: 1.11.0
            Fix the typo of the :attr:`Backend.check_kirchoff` function
            
        Check that the powergrid respects kirchhoff's law.
        This function can be called at any moment (after a powerflow has been run)
        to make sure a powergrid is in a consistent state, or to perform
        some tests for example.

        In order to function properly, this method requires that :func:`Backend.shunt_info` and
        :func:`Backend.sub_from_bus_id` are properly defined. Otherwise the results might be wrong, especially
        for reactive values (q_subs and q_bus bellow)

        Returns
        -------
        p_subs ``numpy.ndarray``
            sum of injected active power at each substations (MW)
        q_subs ``numpy.ndarray``
            sum of injected reactive power at each substations (MVAr)
        p_bus ``numpy.ndarray``
            sum of injected active power at each buses. It is given in form of a matrix, with number of substations as
            row, and number of columns equal to the maximum number of buses for a substation (MW)
        q_bus ``numpy.ndarray``
            sum of injected reactive power at each buses. It is given in form of a matrix, with number of substations as
            row, and number of columns equal to the maximum number of buses for a substation (MVAr)
        diff_v_bus: ``numpy.ndarray`` (2d array)
            difference between maximum voltage and minimum voltage (in kV) (computed for each elements)
            at each bus. It is an array of two dimension:

            - first dimension represents the the substation (between 1 and self.n_sub)
            - second element represents the busbar in the substation (0 or 1 usually)

        """
        cls = type(self)
        p_or, q_or, v_or, *_ = self.lines_or_info()
        p_ex, q_ex, v_ex, *_ = self.lines_ex_info()
        p_gen, q_gen, v_gen = self.generators_info()
        p_load, q_load, v_load = self.loads_info()
        topo_vect = self.get_topo_vect()
        lineor_info = ElTypeInfo(
            topo_vect[cls.line_or_pos_topo_vect],
            p_or,
            q_or,
            v_or,
            )
        lineex_info = ElTypeInfo(
            topo_vect[cls.line_ex_pos_topo_vect],
            p_ex,
            q_ex,
            v_ex,
            )
        load_info = ElTypeInfo(
            topo_vect[cls.load_pos_topo_vect],
            p_load,
            q_load,
            v_load,
            )
        gen_info = ElTypeInfo(
            topo_vect[cls.gen_pos_topo_vect],
            p_gen, q_gen, v_gen,
            )
        if cls.n_storage > 0:
            p_storage, q_storage, v_storage = self.storages_info()
            storage_info = ElTypeInfo(
                topo_vect[cls.storage_pos_topo_vect],
                p_storage, q_storage, v_storage,
            )
        else:
            storage_info = None

        if cls.shunts_data_available:
            p_s, q_s, v_s, bus_s = self.shunt_info()
            shunt_info = ElTypeInfo(
                bus_s,
                p_s, q_s, v_s,
            )
        else:
            shunt_info = None
        
        p_subs, q_subs, p_bus, q_bus, diff_v_bus = cls._aux_check_kirchhoff(lineor_info,
                                                                            lineex_info,
                                                                            load_info,
                                                                            gen_info,
                                                                            storage_info,
                                                                            shunt_info)
        return p_subs, q_subs, p_bus, q_bus, diff_v_bus

    def _fill_names_obj(self):
        """fill the name vectors (**eg** name_line) if not done already in the backend.
        This function is used to fill the name of an object of a class. It will also check the existence
        of these vectors in the class.
        """
        cls = type(self)
        if self.name_line is None:
            if cls.name_line is None:
                line_or_to_subid = cls.line_or_to_subid if cls.line_or_to_subid is not None else self.line_or_to_subid
                line_ex_to_subid = cls.line_ex_to_subid if cls.line_ex_to_subid is not None else self.line_ex_to_subid
                self.name_line = [
                    "{}_{}_{}".format(or_id, ex_id, l_id)
                    for l_id, (or_id, ex_id) in enumerate(
                        zip(line_or_to_subid, line_ex_to_subid)
                    )
                ]
                self.name_line = np.array(self.name_line)
                warnings.warn(
                    "name_line is None so default line names have been assigned to your grid. "
                    "(FYI: Line names are used to make the correspondence between the chronics and the backend)"
                    "This might result in impossibility to load data."
                    '\n\tIf "env.make" properly worked, you can safely ignore this warning.'
                )
            else:
                self.name_line = cls.name_line
            
        if self.name_load is None:
            if cls.name_load is None:
                load_to_subid = cls.load_to_subid if cls.load_to_subid is not None else self.load_to_subid
                self.name_load = [
                    "load_{}_{}".format(bus_id, load_id)
                    for load_id, bus_id in enumerate(load_to_subid)
                ]
                self.name_load = np.array(self.name_load)
                warnings.warn(
                    "name_load is None so default load names have been assigned to your grid. "
                    "(FYI: load names are used to make the correspondence between the chronics and the backend)"
                    "This might result in impossibility to load data."
                    '\n\tIf "env.make" properly worked, you can safely ignore this warning.'
                )
            else:
                self.name_load = cls.name_load
            
        if self.name_gen is None:
            if cls.name_gen is None:
                gen_to_subid = cls.gen_to_subid if cls.gen_to_subid is not None else self.gen_to_subid
                self.name_gen = [
                    "gen_{}_{}".format(bus_id, gen_id)
                    for gen_id, bus_id in enumerate(gen_to_subid)
                ]
                self.name_gen = np.array(self.name_gen)
                warnings.warn(
                    "name_gen is None so default generator names have been assigned to your grid. "
                    "(FYI: generator names are used to make the correspondence between the chronics and "
                    "the backend)"
                    "This might result in impossibility to load data."
                    '\n\tIf "env.make" properly worked, you can safely ignore this warning.'
                )
            else:
                self.name_gen = cls.name_gen
            
        if self.name_sub is None:
            if cls.name_sub is None:
                n_sub = cls.n_sub if cls.n_sub is not None and cls.n_sub > 0 else self.n_sub
                self.name_sub = ["sub_{}".format(sub_id) for sub_id in range(n_sub)]
                self.name_sub = np.array(self.name_sub)
                warnings.warn(
                    "name_sub is None so default substation names have been assigned to your grid. "
                    "(FYI: substation names are used to make the correspondence between the chronics and "
                    "the backend)"
                    "This might result in impossibility to load data."
                    '\n\tIf "env.make" properly worked, you can safely ignore this warning.'
                )
            else:
                self.name_sub = cls.name_sub
            
        if self.name_storage is None:
            if cls.name_storage is None:
                storage_to_subid = cls.storage_to_subid if cls.storage_to_subid is not None else self.storage_to_subid
                self.name_storage = [
                    "storage_{}_{}".format(bus_id, sto_id)
                    for sto_id, bus_id in enumerate(storage_to_subid)
                ]
                self.name_storage = np.array(self.name_storage)
                warnings.warn(
                    "name_storage is None so default storage unit names have been assigned to your grid. "
                    "(FYI: storage names are used to make the correspondence between the chronics and "
                    "the backend)"
                    "This might result in impossibility to load data."
                    '\n\tIf "env.make" properly worked, you can safely ignore this warning.'
                )
            else:
                self.name_storage = cls.name_storage
            
        if cls.shunts_data_available:
            if self.name_shunt is None:
                if cls.name_shunt is None:
                    shunt_to_subid = cls.shunt_to_subid if cls.shunt_to_subid is not None else self.shunt_to_subid
                    self.name_shunt = [
                        "shunt_{}_{}".format(bus_id, sh_id)
                        for sh_id, bus_id in enumerate(shunt_to_subid)
                    ]
                    self.name_shunt = np.array(self.name_shunt)
                    warnings.warn(
                        "name_shunt is None so default storage unit names have been assigned to your grid. "
                        "(FYI: storage names are used to make the correspondence between the chronics and "
                        "the backend)"
                        "This might result in impossibility to load data."
                        '\n\tIf "env.make" properly worked, you can safely ignore this warning.'
                    )
                else:
                    self.name_shunt = cls.name_shunt
                    
    def load_redispacthing_data(self,
                                path : Union[os.PathLike, str],
                                name : Optional[str]="prods_charac.csv") -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        This method will load everything needed for the redispatching and unit commitment problem.

        We don't recommend at all to modify this function.

        Notes
        -----
        Before you use this function, make sure the names of the generators are properly set.
        
        For example you can either read them from the grid (setting self.name_gen) or call 
        self._fill_names_obj() beforehand (this later is done in the environment.)
        
        Parameters
        ----------
        path: ``str``
            Location of the dataframe containing the redispatching data. This dataframe (csv, coma separated)
            should have at least the columns (other columns are ignored, order of the colums do not matter):

            - "name": identifying the name of the generator (should match the names in self.name_gen)
            - "type": one of "thermal", "nuclear", "wind", "solar" or "hydro" representing the type of the generator
            - "pmax": the maximum value the generator can produce (in MW)
            - "pmin": the minimum value the generator can produce (in MW)
            - "max_ramp_up": maximum value the generator can increase its production between two consecutive
              steps TODO make it independant from the duration of the step
            - "max_ramp_down": maximum value the generator can decrease its production between two consecutive
              steps (is positive) TODO make it independant from the duration of the step
            - "start_cost": starting cost of the generator in $ (or any currency you want)
            - "shut_down_cost": cost associated to the shut down of the generator in $ (or any currency you want)
            - "marginal_cost": "average" marginal cost of the generator. For now we don't allow it to vary across
              different steps or episode in $/(MW.time step duration) and NOT $/MWh  (TODO change that)
            - "min_up_time": minimum time a generator need to stay "connected" before we can disconnect it (
              measured in time step)  (TODO change that)
            - "min_down_time": minimum time a generator need to stay "disconnected" before we can connect it again.(
              measured in time step)  (TODO change that)

        name: ``str``
            Name of the dataframe containing the redispatching data. Defaults to 'prods_charac.csv', we don't advise
            to change it.

        """
        self.redispatching_unit_commitment_availble = False

        # for redispatching
        fullpath = os.path.join(path, name)
        if not os.path.exists(fullpath):
            return
        try:
            df = pd.read_csv(fullpath, sep=",")
        except Exception as exc_:
            warnings.warn(
                f'Impossible to load the redispatching data for this environment with error:\n"{exc_}"\n'
                f"Redispatching will be unavailable.\n"
                f"Please make sure \"{name}\" file is a csv (coma ',') separated file."
            )
            return

        mandatory_columns = [
            "type",
            "Pmax",
            "Pmin",
            "max_ramp_up",
            "max_ramp_down",
            "start_cost",
            "shut_down_cost",
            "marginal_cost",
            "min_up_time",
            "min_down_time",
        ]
        for el in mandatory_columns:
            if el not in df.columns:
                warnings.warn(
                    f"Impossible to load the redispatching data for this environment because "
                    f"one of the mandatory column is not present ({el}). Please check the file "
                    f'"{name}" contains all the mandatory columns: {mandatory_columns}'
                )
                return

        gen_info = {}
        for _, row in df.iterrows():
            gen_info[row["name"]] = {
                "type": row["type"],
                "pmax": row["Pmax"],
                "pmin": row["Pmin"],
                "max_ramp_up": row["max_ramp_up"],
                "max_ramp_down": row["max_ramp_down"],
                "start_cost": row["start_cost"],
                "shut_down_cost": row["shut_down_cost"],
                "marginal_cost": row["marginal_cost"],
                "min_up_time": row["min_up_time"],
                "min_down_time": row["min_down_time"],
            }

        self.gen_type = np.full(self.n_gen, fill_value="aaaaaaaaaa")
        self.gen_pmin = np.full(self.n_gen, fill_value=1.0, dtype=dt_float)
        self.gen_pmax = np.full(self.n_gen, fill_value=1.0, dtype=dt_float)
        self.gen_redispatchable = np.full(self.n_gen, fill_value=False, dtype=dt_bool)
        self.gen_max_ramp_up = np.full(self.n_gen, fill_value=0.0, dtype=dt_float)
        self.gen_max_ramp_down = np.full(self.n_gen, fill_value=0.0, dtype=dt_float)
        self.gen_min_uptime = np.full(self.n_gen, fill_value=-1, dtype=dt_int)
        self.gen_min_downtime = np.full(self.n_gen, fill_value=-1, dtype=dt_int)
        self.gen_cost_per_MW = np.full(
            self.n_gen, fill_value=1.0, dtype=dt_float
        )  # marginal cost
        self.gen_startup_cost = np.full(
            self.n_gen, fill_value=1.0, dtype=dt_float
        )  # start cost
        self.gen_shutdown_cost = np.full(
            self.n_gen, fill_value=1.0, dtype=dt_float
        )  # shutdown cost
        self.gen_renewable = np.full(self.n_gen, fill_value=False, dtype=dt_bool)

        for i, gen_nm in enumerate(self.name_gen):
            try:
                tmp_gen = gen_info[gen_nm]
            except KeyError as exc_:
                raise BackendError(
                    f"Impossible to load the redispatching data. The generator {i} with name {gen_nm} "
                    f'could not be located on the description file "{name}".'
                ) from exc_
                
            self.gen_type[i] = str(tmp_gen["type"])
            self.gen_pmin[i] = self._aux_check_finite_float(
                tmp_gen["pmin"], f' for gen. "{gen_nm}" and column "pmin"'
            )
            self.gen_pmax[i] = self._aux_check_finite_float(
                tmp_gen["pmax"], f' for gen. "{gen_nm}" and column "pmax"'
            )
            self.gen_redispatchable[i] = dt_bool(
                tmp_gen["type"] not in ["wind", "solar"]
            )
            tmp = dt_float(tmp_gen["max_ramp_up"])
            if np.isfinite(tmp):
                self.gen_max_ramp_up[i] = tmp
            tmp = dt_float(tmp_gen["max_ramp_down"])
            if np.isfinite(tmp):
                self.gen_max_ramp_down[i] = tmp
            self.gen_min_uptime[i] = dt_int(tmp_gen["min_up_time"])
            self.gen_min_downtime[i] = dt_int(tmp_gen["min_down_time"])
            self.gen_cost_per_MW[i] = dt_float(tmp_gen["marginal_cost"])
            self.gen_startup_cost[i] = dt_float(tmp_gen["start_cost"])
            self.gen_shutdown_cost[i] = dt_float(tmp_gen["shut_down_cost"])
            self.gen_renewable[i] = dt_bool(tmp_gen["type"] in ["wind", "solar"])
            
        self.redispatching_unit_commitment_availble = True

    def _warn_storage_data_ignored(self, path: Union[os.PathLike, str], name: str) -> None:
        """warns when the environment describes storage units (in the file `name`) but the
        backend loaded none from the grid file, otherwise the environment would silently have no storage unit"""
        fullpath = os.path.join(path, name)
        if not os.path.exists(fullpath):
            return
        try:
            nb_described = pd.read_csv(fullpath).shape[0]
        except Exception:
            # this file is not used anyway when there is no storage unit
            return
        if nb_described == 0:
            return
        warnings.warn(f"The file \"{name}\" of this environment describes {nb_described} storage unit(s) but "
                      f"the backend ({type(self).__name__}) did not find any on the grid: this environment "
                      f"has no storage unit." + _hint_storage_not_loaded(type(self), path))

    def load_storage_data(self,
                          path : Union[os.PathLike, str],
                          name: Optional[str] ="storage_units_charac.csv") -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        This method will load everything needed in presence of storage unit on the grid.

        We don't recommend at all to modify this function.
        
        Notes
        -----
        Before you use this function, make sure the names of the generators are properly set.
        
        For example you can either read them from the grid (setting self.name_gen) or call 
        self._fill_names_obj() beforehand (this later is done in the environment.)

        Parameters
        ----------
        path: ``str``
            Location of the dataframe containing the storage unit data. This dataframe (csv, coma separated)
            should have at least the columns. It is mandatory to have it if there are storage units on the grid,
            but it is ignored if not (with a warning if it describes some storage units nonetheless):

            - "name": identifying the name of the unit storage (should match the names in self.name_storage)
            - "type": one of "battery", "pumped_storage" representing the type of the unit storage
            - "Emax": the maximum energy capacity the unit can store (in MWh)
            - "Emin": the minimum energy capacity the unit can store (in MWh) [it can be >0 if a battery cannot be
              completely empty for example]
            - "max_p_prod": maximum flow the battery can absorb in MW
            - "max_p_absorb": maximum flow the battery can produce in MW
            - "marginal_cost": cost in $ (or any currency, really) of usage of the battery.
            - "power_discharge_loss" (optional): power loss in the battery in MW (the capacity will decrease constantly
              of this amount). Set it to 0.0 to deactivate it. If not present, it is set to 0.
            - "charging_efficiency" (optional):
               Float between 0. and 1. 1. means that if the grid provides 1MW (for ex. 1MW for 1h) to the storage
               capacity, then the
               state of charge of the battery will increase of 1MWh. If this efficiency is 0.5 then if 1MWh
               if provided by the grid, then only 0.5MWh will be stored.
            - "discharging_efficiency" (optional): battery efficiency when it is discharged. 1.0 means if you want to
              get 1MWh on the grid, the battery state of charge will decrease by 1MWh. If this is 33% then it
              means if you want to get (grid point of view) 1MWh on the grid, you need to decrease the
              state of charge of 3MWh.

        name: ``str``
            Name of the dataframe containing the redispatching data. Defaults to 'prods_charac.csv', we don't advise
            to change it.

        Notes
        -----
        The battery efficiency defined as the "AC-AC" round trip efficiency is, with the convention above, defined
        as `charging_efficiency * discharging_efficency` (see
        https://www.greeningthegrid.org/news/new-resource-grid-scale-battery-storage-frequently-asked-questions-1
        for further references)
        """

        if self.n_storage == 0:
            # set the "no battery state" if there are none
            type(self).set_no_storage()
            self._warn_storage_data_ignored(path, name)
            return

        # for storage unit information
        fullpath = os.path.join(path, name)
        if not os.path.exists(fullpath):
            raise BackendError(
                f"There are {self.n_storage} storage unit(s) on the grid, yet we could not locate their description."
                f'Please make sure to have a file "{name}" where the environment data are located.'
                f'For this environment the location is "{path}"'
            )

        try:
            df = pd.read_csv(fullpath)
        except Exception as exc_:
            raise BackendError(
                f"There are storage unit on the grid, yet we could not locate their description."
                f'Please make sure to have a file "{name}" where the environment data are located.'
                f'For this environment the location is "{path}"'
            ) from exc_
        mandatory_colnames = [
            "name",
            "type",
            "Emax",
            "Emin",
            "max_p_prod",
            "max_p_absorb",
            "marginal_cost",
        ]
        for el in mandatory_colnames:
            if el not in df.columns:
                raise BackendError(
                    f"There are storage unit on the grid, yet we could not properly load their "
                    f"description. Please make sure the csv {name} contains all the columns "
                    f"{mandatory_colnames}"
                )

        stor_info = {}
        for _, row in df.iterrows():
            stor_info[row["name"]] = {
                "name": row["name"],
                "type": row["type"],
                "Emax": row["Emax"],
                "Emin": row["Emin"],
                "max_p_prod": row["max_p_prod"],
                "max_p_absorb": row["max_p_absorb"],
                "marginal_cost": row["marginal_cost"],
            }
            if "power_loss" in row:
                stor_info[row["name"]]["power_loss"] = row["power_loss"]
            else:
                stor_info[row["name"]]["power_loss"] = 0.0
            if "charging_efficiency" in row:
                stor_info[row["name"]]["charging_efficiency"] = row[
                    "charging_efficiency"
                ]
            else:
                stor_info[row["name"]]["charging_efficiency"] = 1.0
            if "discharging_efficiency" in row:
                stor_info[row["name"]]["discharging_efficiency"] = row[
                    "discharging_efficiency"
                ]
            else:
                stor_info[row["name"]]["discharging_efficiency"] = 1.0

        self.storage_type = np.full(self.n_storage, fill_value="aaaaaaaaaa")
        self.storage_Emax = np.full(self.n_storage, fill_value=1.0, dtype=dt_float)
        self.storage_Emin = np.full(self.n_storage, fill_value=0.0, dtype=dt_float)
        self.storage_max_p_prod = np.full(
            self.n_storage, fill_value=1.0, dtype=dt_float
        )
        self.storage_max_p_absorb = np.full(
            self.n_storage, fill_value=1.0, dtype=dt_float
        )
        self.storage_marginal_cost = np.full(
            self.n_storage, fill_value=1.0, dtype=dt_float
        )
        self.storage_loss = np.full(self.n_storage, fill_value=0.0, dtype=dt_float)
        self.storage_charging_efficiency = np.full(
            self.n_storage, fill_value=1.0, dtype=dt_float
        )
        self.storage_discharging_efficiency = np.full(
            self.n_storage, fill_value=1.0, dtype=dt_float
        )

        for i, sto_nm in enumerate(self.name_storage):
            try:
                tmp_sto = stor_info[sto_nm]
            except KeyError as exc_:
                raise BackendError(
                    f"Impossible to load the storage data. The storage unit {i} with name {sto_nm} "
                    f'could not be located on the description file "{name}" with error : \n'
                    f"{exc_}."
                )

            self.storage_type[i] = str(tmp_sto["type"])
            self.storage_Emax[i] = self._aux_check_finite_float(
                tmp_sto["Emax"], f' for {sto_nm} and column "Emax"'
            )
            self.storage_Emin[i] = self._aux_check_finite_float(
                tmp_sto["Emin"], f' for {sto_nm} and column "Emin"'
            )
            self.storage_max_p_prod[i] = self._aux_check_finite_float(
                tmp_sto["max_p_prod"], f' for {sto_nm} and column "max_p_prod"'
            )
            self.storage_max_p_absorb[i] = self._aux_check_finite_float(
                tmp_sto["max_p_absorb"], f' for {sto_nm} and column "max_p_absorb"'
            )
            self.storage_marginal_cost[i] = self._aux_check_finite_float(
                tmp_sto["marginal_cost"], f' for {sto_nm} and column "marginal_cost"'
            )
            self.storage_loss[i] = self._aux_check_finite_float(
                tmp_sto["power_loss"], f' for {sto_nm} and column "power_loss"'
            )
            self.storage_charging_efficiency[i] = self._aux_check_finite_float(
                tmp_sto["charging_efficiency"],
                f' for {sto_nm} and column "charging_efficiency"',
            )
            self.storage_discharging_efficiency[i] = self._aux_check_finite_float(
                tmp_sto["discharging_efficiency"],
                f' for {sto_nm} and column "discharging_efficiency"',
            )

    def _aux_check_finite_float(self, nb_ : float, str_ : Optional[str]="") -> dt_float:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        check and returns if correct that a number is convertible to `dt_float` and that it's finite

        """
        tmp = dt_float(nb_)
        if not np.isfinite(tmp):
            raise BackendError(
                f"Infinite number met for a number that should be finite. Please check your data {str_}"
            )
        return tmp

    def load_grid_layout(self,
                         path : Union[os.PathLike, str],
                         name: Optional[str] ="grid_layout.json") -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

        We don't recommend at all to modify this function.

        This function loads the layout (eg the coordinates of each substation) for the powergrid.

        Parameters
        ----------
        path: ``str``
            TODO
        name: ``str``
            TODO

        """
        full_fn = os.path.join(path, name)
        if not os.path.exists(full_fn):
            return Exception("File {} does not exist".format(full_fn))
        try:
            with open(full_fn, "r") as f:
                dict_ = json.load(f)
        except Exception as e:
            return e

        new_grid_layout = {}
        for el in self.name_sub:
            if el not in dict_:
                return Exception("substation named {} not in layout".format(el))
            tmp = dict_[el]
            try:
                x, y = tmp
                x = dt_float(x)
                y = dt_float(y)
                new_grid_layout[el] = (x, y)
            except Exception as e_:
                return Exception(
                    "fail to convert coordinates for {} into list of coordinates with error {}"
                    "".format(el, e_)
                )

        self.attach_layout(grid_layout=new_grid_layout)

    def _aux_get_line_status_to_set(self, line_status) -> np.ndarray:
        line_status = 2 * line_status - 1
        line_status = line_status.astype(dt_int)
        return line_status

    def get_action_to_set(self) -> "CompleteAction":
        """
        Get the action to set another backend to represent the internal state of this current backend.

        It handles also the information about the shunts if available

        Returns
        -------
        res: :class:`grid2op.Action.CompleteAction`
            The complete action to set a backend to the internal state of `self`

        """
        line_status = self._aux_get_line_status_to_set(self.get_line_status())
        topo_vect = self.get_topo_vect()
        if np.all(topo_vect == -1):
            raise RuntimeError(
                "The get_action_to_set should not be used after a divergence of the powerflow"
            )
        prod_p, _, prod_v = self.generators_info()
        load_p, load_q, _ = self.loads_info()
        if type(self)._complete_action_class is None:
            # some bug in multiprocessing, this was not set
            # sub processes
            from grid2op.Action import CompleteAction
            type(self)._complete_action_class = CompleteAction.init_grid(type(self))
        set_me = self._complete_action_class()  # pylint: disable=not-callable
        dict_ = {
            "set_line_status": line_status,
            "set_bus": topo_vect.copy(),
            "injection": {
                "prod_p": prod_p.copy(),
                "prod_v": prod_v.copy(),
                "load_p": load_p.copy(),
                "load_q": load_q.copy(),
            },
        }

        if type(self).shunts_data_available:
            p_s, q_s, bus_s = self.get_shunt_setpoint()
            dict_["shunt"] = {"shunt_bus": bus_s}
            if (bus_s >= 1).sum():
                dict_["shunt"]["shunt_p"] = p_s
                dict_["shunt"]["shunt_q"] = q_s

        if self.n_storage > 0:
            sto_p, *_ = self.storages_info()
            dict_["set_storage"] = 1.0 * sto_p

        set_me.update(dict_)
        return set_me

    def get_shunt_setpoint(self):
        """INTERNAL
        
        Is called in "get_action_to_set" but also in "EnvPrevState.update_from_backend"
        
        This gives the proper input to provide to the shunt (in an action or a backend action) to have 
        the right outcome.
        """
        p_s, q_s, sh_v, bus_s = self.shunt_info()
        if (bus_s >= 1).any():
            sh_conn = bus_s > 0
            mults = (self._sh_vnkv[sh_conn].astype(np.float64) / sh_v[sh_conn].astype(np.float64)) ** 2
            p_s[sh_conn] *= mults
            q_s[sh_conn] *= mults
        p_s[bus_s == -1] = np.nan
        q_s[bus_s == -1] = np.nan
        return p_s, q_s, bus_s
        
    def update_from_obs(self,
                        obs: "CompleteObservation",
                        force_update: Optional[bool]=False) -> "_BackendAction":
        """
        Takes an observation as input and update the internal state of `self` to match the state of the backend
        that produced this observation.

        Only the "line_status", "topo_vect", "prod_p", "prod_v", "load_p" and "load_q" attributes of the
        observations are used.

        Notes
        -----
        If the observation is not perfect (for example with noise, or partial) this method will not work. You need
        to pass it a complete observation.

        For example, you might want to consider to have a state estimator if that is the case.

        Parameters
        ----------
        obs: :class:`grid2op.Observation.CompleteObservation`
            A complete observation describing the state of the grid you want this backend to be in.
        force_update : bool
            If set to ``True`` the backend will be updated without checking the type of the observation
            you used. This is dangerous. Default value is ``False`` (safe).

        """
        # lazy loading to prevent circular references
        from grid2op.Observation import CompleteObservation

        if (not force_update) and (not isinstance(obs, CompleteObservation)):
            raise BackendError(
                "Impossible to set a backend to a state not represented by a "
                '"grid2op.Observation.CompleteObservation".'
            )

        cls = type(self)
        backend_action : "_BackendAction" = cls.my_bk_act_class()  # pylint: disable=not-callable  
        act = cls._complete_action_class()  # pylint: disable=not-callable
        line_status = self._aux_get_line_status_to_set(obs.line_status)
        # skip the action part and update directly the backend action !
        dict_ = {
            "set_bus": obs.topo_vect,
            "set_line_status": line_status,
            "injection": {
                "prod_p": obs._get_gen_p_for_forecasts(),
                "prod_v": obs._get_gen_v_for_forecasts(),
                "load_p": obs._get_load_p_for_forecasts(),
                "load_q": obs._get_load_q_for_forecasts(),
            },
        }

        if cls.shunts_data_available and type(obs).shunts_data_available:
            if cls.n_shunt > 0 and "_shunt_bus" not in (type(obs).attr_list_set | set(type(obs).attr_list_json)):
                raise BackendError(
                    "Impossible to set the backend to the state given by the observation: shunts data "
                    "are not present in the observation."
                )
            res_shunt = self.get_shunt_info_from_obs(obs)
            dict_["shunt"] = res_shunt
        elif cls.shunts_data_available and not type(obs).shunts_data_available:
            warnings.warn("Backend supports shunt but not the observation. This behaviour is non standard.")
        act.update(dict_)
        backend_action += act
        self.apply_action_public(backend_action)
        backend_action.reset()  # already processed by the backend
        return backend_action

    def get_shunt_info_from_obs(self,
                                obs: "CompleteObservation") -> Dict:
        """
        INTERNAL
        
        Used in update_from_obs and also in simulate
        
        Returns the dict to pass to an action space to update the shunts.
        
        Supposes that the shunts are available (type(self).shunts_data_available is True)
        """
        dict_ = {"shunt_bus": obs._shunt_bus}
        shunt_co = obs._shunt_bus >= 1
        if shunt_co.any():
            # cast in np.float64 is required to make some tests pass at precision 1e-6
            # otherwise there are rounding errors when dividing
            mults = (self._sh_vnkv.astype(np.float64) / obs._shunt_v.astype(np.float64)) ** 2
            sh_p = (obs._shunt_p.astype(np.float64) * mults).astype(dt_float)
            sh_q = (obs._shunt_q.astype(np.float64) * mults).astype(dt_float)
            sh_p[~shunt_co] = np.nan
            sh_q[~shunt_co] = np.nan
            dict_["shunt_p"] = sh_p
            dict_["shunt_q"] = sh_q
        return dict_
    
    def assert_grid_correct(self, _local_dir_cls=None) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is done as it should be by the Environment
            
        """

        if hasattr(self, "_missing_two_busbars_support_info"):
            if self._missing_two_busbars_support_info:
                warnings.warn("The backend implementation you are using is probably too old to take advantage of the "
                            "new feature added in grid2op 1.10.0: the possibility "
                            "to have more than 2 busbars per substations (or not). "
                            "To silence this warning, you can modify the `load_grid` implementation "
                            "of your backend and either call:\n"
                            "- self.can_handle_more_than_2_busbar if the current implementation "
                            "   can handle more than 2 busbsars OR\n"
                            "- self.cannot_handle_more_than_2_busbar if not."
                            "\nAnd of course, ideally, if the current implementation "
                            "of your backend cannot "
                            "handle more than 2 busbars per substation, then change it :-)\n"
                            "Your backend will behave as if it did not support it.")
                self._missing_two_busbars_support_info = False
                self.n_busbar_per_sub = DEFAULT_N_BUSBAR_PER_SUB
        else:
            self._missing_two_busbars_support_info = False
            self.n_busbar_per_sub = DEFAULT_N_BUSBAR_PER_SUB
            warnings.warn("Your backend is missing the `_missing_two_busbars_support_info` "
                          "attribute. This is known issue in lightims2grid <= 0.7.5. Please "
                          "upgrade your backend. This will raise an error in the future.")
            
        if hasattr(self, "_missing_detachment_support_info"):
            if self._missing_detachment_support_info:
                warnings.warn("The backend implementation you are using is probably too old to take advantage of the "
                            "new feature added in grid2op 1.11.0: the possibility "
                            "to detach loads or generators without leading to an immediate game over. "
                            "To silence this warning, you can modify the `load_grid` implementation "
                            "of your backend and either call:\n"
                            "- self.can_handle_detachment if the current implementation "
                            "   can handle detachments OR\n"
                            "- self.cannot_handle_detachment if not."
                            "\nAnd of course, ideally, if the current implementation "
                            "of your backend cannot handle detachment then change it :-)\n"
                            "Your backend will behave as if it did not support it.")
                self._missing_detachment_support_info = False
                self.detachment_is_allowed = DEFAULT_ALLOW_DETACHMENT
        else:
            self._missing_detachment_support_info = False
            self.detachment_is_allowed = DEFAULT_ALLOW_DETACHMENT
            warnings.warn("Your backend is missing the `_missing_detachment_support_info` "
                          "attribute.")
        
        orig_type = type(self)
        if orig_type.my_bk_act_class is None and orig_type._INIT_GRID_CLS is None:
            # NB the second part of the "if": `orig_type._INIT_GRID_CLS is None` 
            # has been added in grid2Op 1.10.3 to handle multiprocessing correctly:
            # classes passed in multi processing should not be initialized a second time
            
            # class is already initialized
            # and set up the proper class and everything
            self._init_class_attr()
            
            future_cls = orig_type.init_grid(
                type(self), _local_dir_cls=_local_dir_cls
            )
            self.__class__ = future_cls
            
            # reset the attribute of the grid2op.Backend.Backend class
            # that can be messed up with depending on the initialization of the backend
            Backend._clear_class_attribute()  # reset totally the grid2op Backend type
            
            # only reset the attributes that could be modified by the environment while keeping the 
            # attribute that can be defined in the Backend implementation (eg support of shunt)
            orig_type._clear_grid_dependant_class_attributes() 
            
        my_cls = type(self)
        my_cls._add_internal_classes(_local_dir_cls)
        self._remove_my_attr_cls()
        
        # speed optim
        self._disconnected_during_cf = np.full(my_cls.n_line, fill_value=-1, dtype=dt_int)

    @classmethod
    def _add_internal_classes(cls, _local_dir_cls):
        # lazy loading
        from grid2op.Action import CompleteAction
        from grid2op.Action._backendAction import _BackendAction
        
        cls.my_bk_act_class = _BackendAction.init_grid(cls, _local_dir_cls=_local_dir_cls)
        cls._complete_action_class = CompleteAction.init_grid(cls, _local_dir_cls=_local_dir_cls)
        cls._complete_action_class._add_shunt_data()
        cls._complete_action_class._update_value_set()
        cls.assert_grid_correct_cls()
        
    def _remove_my_attr_cls(self):
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\
            
        This function is called at the end of :func:`Backend.assert_grid_correct` and it "cleans" the attribute of the
        backend object that are stored in the class now, to avoid discrepency between what has been read from the 
        grid and what have been processed by grid2op (for example in "compatibility" mode, storage are deactivated, so
        `self.n_storage` would be different that `type(self).n_storage`)
        
        For this to work, the grid must first be initialized correctly, with the proper type (name of the environment
        in the class name !)
        """
        cls = type(self)
        if cls._CLS_DICT_EXTENDED is not None:
            for attr_nm, val in cls._CLS_DICT_EXTENDED.items():
                if hasattr(self, attr_nm) and hasattr(cls, attr_nm):
                    if id(getattr(self, attr_nm)) != id(getattr(cls, attr_nm)):
                        delattr(self, attr_nm)
        
    def assert_grid_correct_after_powerflow(self) -> None:
        """
        INTERNAL

        .. warning:: /!\\\\ Internal, do not use unless you know what you are doing /!\\\\

            This is done as it should be by the Environment

        This method is called by the environment. It ensure that the backend remains consistent even after a powerflow
        has be run with :func:`Backend.runpf` method.

        :raise: :class:`grid2op.Exceptions.EnvError` and possibly all of its derived class.
        """

        # test the results gives the proper size
        tmp = self.get_line_status()
        if tmp.shape[0] != self.n_line:
            raise IncorrectNumberOfLines('returned by "backend.get_line_status()"')
        if (~np.isfinite(tmp)).any():
            raise EnvError(type(self).ERR_INIT_POWERFLOW)
        tmp = self.get_line_flow()
        if tmp.shape[0] != self.n_line:
            raise IncorrectNumberOfLines('returned by "backend.get_line_flow()"')
        if (~np.isfinite(tmp)).any():
            raise EnvError(type(self).ERR_INIT_POWERFLOW)
        tmp = self.get_thermal_limit()
        if tmp.shape[0] != self.n_line:
            raise IncorrectNumberOfLines('returned by "backend.get_thermal_limit()"')
        if (~np.isfinite(tmp)).any():
            raise EnvError(type(self).ERR_INIT_POWERFLOW)
        tmp = self.get_line_overflow()
        if tmp.shape[0] != self.n_line:
            raise IncorrectNumberOfLines('returned by "backend.get_line_overflow()"')
        if (~np.isfinite(tmp)).any():
            raise EnvError(type(self).ERR_INIT_POWERFLOW)

        tmp = self.generators_info()
        if len(tmp) != 3:
            raise EnvError(
                '"generators_info()" should return a tuple with 3 elements: p, q and v'
            )
        for el in tmp:
            if el.shape[0] != self.n_gen:
                raise IncorrectNumberOfGenerators(
                    'returned by "backend.generators_info()"'
                )
        tmp = self.loads_info()
        if len(tmp) != 3:
            raise EnvError(
                '"loads_info()" should return a tuple with 3 elements: p, q and v'
            )
        for el in tmp:
            if el.shape[0] != self.n_load:
                raise IncorrectNumberOfLoads('returned by "backend.loads_info()"')
        tmp = self.lines_or_info()
        if len(tmp) != 4:
            raise EnvError(
                '"lines_or_info()" should return a tuple with 4 elements: p, q, v and a'
            )
        for el in tmp:
            if el.shape[0] != self.n_line:
                raise IncorrectNumberOfLines('returned by "backend.lines_or_info()"')
        tmp = self.lines_ex_info()
        if len(tmp) != 4:
            raise EnvError(
                '"lines_ex_info()" should return a tuple with 4 elements: p, q, v and a'
            )
        for el in tmp:
            if el.shape[0] != self.n_line:
                raise IncorrectNumberOfLines('returned by "backend.lines_ex_info()"')

        if self.n_storage > 0:
            tmp = self.storages_info()
            if len(tmp) != 3:
                raise EnvError(
                    '"storages_info()" should return a tuple with 3 elements: p, q and v'
                )
            for el in tmp:
                if el.shape[0] != self.n_storage:
                    raise IncorrectNumberOfLines(
                        'returned by "backend.storages_info()"'
                    )

        tmp = self.get_topo_vect()
        if tmp.shape[0] != self.sub_info.sum():
            raise IncorrectNumberOfElements('returned by "backend.get_topo_vect()"')

        if (~np.isfinite(tmp)).any():
            raise EnvError(
                'Some components of "backend.get_topo_vect()" are not finite. This should be integer.'
            )

    def get_class_added_name(self) -> str:
        """
        .. versionadded: 1.11.0

        This function allows to customize the name added in the generated classes
        by default.
        
        It can be usefull for example if multiple instance of your backend can have different
        ordering even if they are loaded with the same backend class.
        
        This should not be modified except if you code a specific backend class.
        
        Returns
        -------
        ``str``:
            The added name added to the class
        """
        return type(self).__name__
