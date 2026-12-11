# Copyright (c) 2019-2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import warnings
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import numpy as np

from grid2op.Environment.protection.protection_solver import rho_from_reference_limits
from grid2op.Exceptions import Grid2OpException, OpponentError
from grid2op.Opponent.weightedRandomOpponent import WeightedRandomOpponent

if TYPE_CHECKING:
    from grid2op.Action import ActionSpace, BaseAction
    from grid2op.Environment import BaseEnv
    from grid2op.Observation import BaseObservation
    from grid2op.Backend import Backend


class LookaheadLineOpponent(WeightedRandomOpponent):
    """
    This opponent disconnects, among the attackable lines `lines_attacked`, the connected line whose
    disconnection gives the highest maximum usage rate (``rho``) on the grid state of the current observation.

    Each candidate is evaluated on the backend of the simulator of the current observation
    (:func:`grid2op.Observation.BaseObservation.get_simulator`), set to the state of that observation
    (topology, productions and voltages, consumptions, shunts and storage power) and then disconnected, without
    protections or cooldowns. The power flows are AC, or DC if the environment was created with
    ``ENV_DC=True`` (a later change of the parameters is not seen). One power flow without any attack is run
    first, as a reference. A decision with N candidates copies the backend once and runs N + 2 power flows:
    the reference, one per candidate, and the AC power flow that ``get_simulator`` runs when it builds the
    simulator, whose result is not used.
    A candidate whose power flow does not converge, or gives a non-finite usage rate, counts as the strongest
    attack. Candidates are scanned in the order of `lines_attacked`, and equal scores go to the line listed first.
    No random number is used to choose the line.

    The candidates are ranked on the grid state of the observation the opponent receives, so the opponent knows
    no more about the grid than the agent does when it chooses its action. The injections of the next step, the
    action the agent plays at the same step (``agent_action`` and ``env_action``), the maintenance schedule and
    the forecasts are not used. With a noisy observation, it ranks on the noisy values.

    The time of the attack follows the :class:`WeightedRandomOpponent` rule (uniform in the next
    `attack_period` steps once an attack is possible). The line is chosen when that time comes. If the attack
    is then rejected because the opponent does not have enough budget yet, the same line is attacked as soon
    as the budget allows, as long as it is still connected (otherwise a new line is chosen). So the simulations
    run once per choice of line. These power flows are not added to the count of the agent's simulations
    (``env.nb_highres_called``).

    The opponent attacks the most loaded connected attackable line (highest current ``rho``) instead when the
    simulator cannot rank the candidates:

    - the simulator cannot be used, for example because forecasts were deactivated after the environment was
      created (``env.deactivate_forecast()``, or a :class:`grid2op.gym_compat.GymEnv`, where
      ``with_forecast=False`` is the default). If the environment can never build a simulator (for example
      because its backend cannot be copied), an :class:`grid2op.Exceptions.OpponentError` is raised when the
      environment is created instead.
    - the reference power flow does not converge, or gives a non-finite usage rate, so that a failure of the
      candidates would not come from the attack.

    In both cases a warning is issued, at most once per episode.

    Notes
    -----
    To compare this opponent with a :class:`WeightedRandomOpponent` at the same attack times, pass
    ``independent_timing=True`` in the `kwargs_opponent` of both environments and seed them the same way.
    They then attack at the same steps, as long as each of them still has a connected attackable line
    when its attack time comes.

    The `rho_normalization` argument of :class:`WeightedRandomOpponent` is not used. A warning is issued if
    it is given.

    Examples
    --------

    .. code-block:: python

        import grid2op
        from grid2op.Action import PowerlineSetAction
        from grid2op.Opponent import LookaheadLineOpponent, BaseActionBudget

        env = grid2op.make("l2rpn_case14_sandbox",
                           opponent_attack_cooldown=12 * 24,
                           opponent_attack_duration=12 * 4,
                           opponent_budget_per_ts=0.17,
                           opponent_init_budget=144.,
                           opponent_action_class=PowerlineSetAction,
                           opponent_class=LookaheadLineOpponent,
                           opponent_budget_class=BaseActionBudget,
                           kwargs_opponent={"lines_attacked": ["1_3_3", "1_4_4", "3_6_15"],
                                            "attack_period": 12 * 24,
                                            "independent_timing": True})
    """

    def __init__(self, action_space: "ActionSpace") -> None:
        WeightedRandomOpponent.__init__(self, action_space)
        self._pending_position = None
        self._reuse_pending = False
        self._warned_no_simulator = False
        self._is_dc = False

    def init(self,
             partial_env: "BaseEnv",
             lines_attacked: Sequence[str] = (),
             rho_normalization: Optional[Sequence[float]] = None,
             attack_period: int = 12 * 24,
             independent_timing: bool = False,
             **kwargs) -> None:
        if rho_normalization is not None and len(rho_normalization):
            warnings.warn("LookaheadLineOpponent does not use `rho_normalization`, the value given is ignored.",
                          stacklevel=2)
        # the usage rate normalization is only used to sample a line, which this opponent does not do
        super().init(partial_env,
                     lines_attacked=lines_attacked,
                     rho_normalization=[1.0] * len(lines_attacked),
                     attack_period=attack_period,
                     independent_timing=independent_timing,
                     **kwargs)
        # the power flows follow the environment: AC, or DC with ENV_DC
        self._is_dc = bool(partial_env.parameters.ENV_DC)
        obs_space = getattr(partial_env, "_observation_space", None)
        if obs_space is not None:
            self._check_simulator(obs_space.obs_env)

    @staticmethod
    def _check_simulator(obs_env: Optional["BaseEnv"]) -> None:
        """Raise an `OpponentError` if no simulator can be built from the environment of the observations."""
        from grid2op.simulator import Simulator  # lazy import to prevent circular references
        try:
            if obs_env is None or not obs_env.is_valid():
                raise OpponentError("there is no environment to simulate with, or it cannot be copied")
            Simulator(backend=obs_env.backend).close()
        except Exception as exc:
            raise OpponentError("LookaheadLineOpponent needs `obs.get_simulator()`, which this environment "
                                "cannot provide (for example because its backend cannot be copied).") from exc

    def reset(self, initial_budget: float) -> None:
        super().reset(initial_budget)
        self._pending_position = None
        self._warned_no_simulator = False

    def attack(self,
               observation: Optional["BaseObservation"],
               agent_action: Optional["BaseAction"],
               env_action: Optional["BaseAction"],
               budget: float,
               previous_fails: bool) -> Tuple[Optional["BaseAction"], Optional[int]]:
        # previous_fails is True when the attack chosen at the previous step was rejected, for example because
        # the budget was short: the same line is then attacked again, without new simulations, if it is still
        # connected
        self._reuse_pending = bool(previous_fails)
        try:
            return super().attack(observation, agent_action, env_action, budget, previous_fails)
        finally:
            self._reuse_pending = False

    def _choose_attack(self,
                       observation: "BaseObservation",
                       status: np.ndarray,
                       agent_action: Optional["BaseAction"] = None,
                       env_action: Optional["BaseAction"] = None) -> Optional["BaseAction"]:
        """
        Return the attack on the connected attackable line whose simulated disconnection leads
        to the highest maximum usage rate (see the class documentation).
        """
        pending = self._pending_position
        if self._reuse_pending and pending is not None and status[pending]:
            return self._attacks[pending]
        scores = self._simulated_scores(observation, status)
        if scores is None:
            scores = np.asarray(observation.rho[self._lines_ids], dtype=float)
            scores = np.where(np.isfinite(scores), scores, np.inf)
        pending = self._best_position(scores, status)
        self._pending_position = pending
        return None if pending is None else self._attacks[pending]

    def _best_position(self, scores: np.ndarray, status: np.ndarray) -> Optional[int]:
        best = None
        for position in np.flatnonzero(status):
            if best is None or scores[position] > scores[best]:
                best = int(position)
        return best

    @staticmethod
    def _rho_after(backend: "Backend",
                   observation: "BaseObservation",
                   attack: Optional["BaseAction"],
                   is_dc: bool = False) -> Optional[np.ndarray]:
        """
        Set `backend` to the state of `observation`, apply `attack` (if not ``None``) and run a power flow. Return
        the usage rates, or ``None`` if the power flow does not converge.
        """
        # update_from_obs applies the observation (topology, injections, shunts) and returns its backend action.
        # That action keeps the topology of the observation, so adding the attack leaves the other busbars in
        # service. Its storage power is 0, so the observed one is set here.
        backend_action = backend.update_from_obs(observation, force_update=True)
        if attack is not None:
            backend_action += attack
        if type(observation).n_storage:
            backend_action.set_storage(observation.storage_power)
        backend.apply_action_public(backend_action)
        converged, _ = backend.runpf(is_dc=is_dc)
        if not converged:
            return None
        # usage rates relative to the limits of the protections of the environment (kept in the observation),
        # not to the limits the backend read in its grid file
        ref_limit_or, ref_limit_ex = observation._get_reference_limits()
        *_, rho = rho_from_reference_limits(backend.get_line_flow(), backend.get_line_flow_ex(),
                                            ref_limit_or, ref_limit_ex)
        return np.asarray(rho, dtype=float)

    def _simulated_scores(self, observation: "BaseObservation", status: np.ndarray) -> Optional[np.ndarray]:
        """
        The maximum usage rate after the disconnection of each connected attackable line (``np.inf`` when
        the power flow does not converge or gives a non-finite usage rate), or ``None`` when the simulator
        cannot rank them (see the class documentation).
        """
        simulator = None
        try:
            simulator = observation.get_simulator()
            # one copy of the backend for the whole decision (the simulator owns it and closes it).
            # get_simulator takes its own power flow off env.nb_highres_called, as it does for an agent, and the
            # power flows below run on the backend directly, so none of them is counted as the agent's
            backend = simulator.backend
            reference = self._rho_after(backend, observation, None, self._is_dc)
            if reference is None or not np.all(np.isfinite(reference)):
                self._warn_fallback("the power flow without attack does not converge or gives a non-finite "
                                    "usage rate")
                return None
            scores = np.full(len(self._lines_ids), -np.inf)
            for position in np.flatnonzero(status):
                rho = self._rho_after(backend, observation, self._attacks[position], self._is_dc)
                scores[position] = np.inf if rho is None or not np.all(np.isfinite(rho)) else float(np.max(rho))
        except Grid2OpException as exc:
            reason = exc
            if simulator is None:
                # init checked that a simulator can be built, so most likely the forecasts were deactivated since then
                reason = (f"the observation cannot build a simulator: {exc} If the forecasts were deactivated, "
                          f"reactivate them with env.reactivate_forecast() (a GymEnv needs with_forecast=True)")
            self._warn_fallback(reason)
            return None
        finally:
            if simulator is not None:
                simulator.close()
        return scores

    def _warn_fallback(self, reason) -> None:
        if not self._warned_no_simulator:
            warnings.warn(f"LookaheadLineOpponent cannot rank the attacks ({reason}). It attacks the most loaded "
                          f"connected attackable line instead.", stacklevel=2)
            self._warned_no_simulator = True

    def _custom_deepcopy_for_copy(self, new_obj, dict_=None):
        super()._custom_deepcopy_for_copy(new_obj, dict_)
        new_obj._pending_position = self._pending_position
        new_obj._reuse_pending = False
        new_obj._warned_no_simulator = self._warned_no_simulator
        new_obj._is_dc = self._is_dc
