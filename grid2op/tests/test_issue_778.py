# Copyright (c) 2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import copy
import unittest
import warnings

import numpy as np

import grid2op
from grid2op.Action import CompleteAction, PlayableAction
from grid2op.Exceptions import AmbiguousAction, IllegalRedispatching
from grid2op.Environment.dispatch import BaseRedispatchSolver, DefaultRedispatchSolver
from grid2op.Observation import CompleteObservation
from grid2op.Space import GridObjects


class PlayableActionWithLoadQ(PlayableAction):
    authorized_keys = PlayableAction.authorized_keys | {"injection"}
    attr_list_vect = PlayableAction.attr_list_vect + ["load_q"]

    def __init__(self, *_args, **_kwargs):
        super().__init__(*_args, **_kwargs)
        self.authorized_keys_to_digest["injection"] = self._digest_injection


class RecordingSolver(BaseRedispatchSolver):
    def __init__(self):
        super().__init__()
        self.default = DefaultRedispatchSolver()
        self.contributions = []

    def solve(self, constraints, state):
        self.contributions.append(dict(constraints.contributions))
        return self.default.solve(constraints, state)


class TestIssue778(unittest.TestCase):
    def setUp(self):
        self.solver = RecordingSolver()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.env = grid2op.make(
                "educ_case14_storage",
                test=True,
                action_class=PlayableActionWithLoadQ,
                observation_class=CompleteObservation,
                redispatch_solver=self.solver,
                _add_to_name=type(self).__name__,
            )
        self.solver = self.env._redispatch_solver
        self.obs = self.env.reset(seed=0, options={"time serie id": 1})

    def _baseline_steps(self, count):
        baseline = self.env.copy()
        try:
            observations = []
            for _ in range(count):
                obs, _, done, info = baseline.step(baseline.action_space({}))
                self.assertFalse(done, info["exception"])
                observations.append((obs.load_p.copy(), obs.load_q.copy()))
            return observations
        finally:
            baseline.close()

    def tearDown(self):
        self.env.close()

    def test_partial_cut_is_capped_and_dispatched(self):
        (baseline_p, baseline_q), = self._baseline_steps(1)
        load_id = int(np.argmax(baseline_p))
        load_before = float(baseline_p[load_id])
        q_before = float(baseline_q[load_id])
        cut = min(2.0, load_before)
        action = self.env.action_space({"load_p_cut_target": [(load_id, cut)]})

        obs, _, done, info = self.env.step(action)

        self.assertFalse(done, info["exception"])
        self.assertAlmostEqual(obs.load_p[load_id], load_before - cut, places=4)
        self.assertAlmostEqual(obs.load_p_cut[load_id], cut, places=4)
        expected_q = q_before * (load_before - cut) / load_before
        self.assertAlmostEqual(obs.load_q[load_id], expected_q, places=4)
        contributions = self.solver.contributions[-1]
        self.assertAlmostEqual(contributions["load_p_cut"], -cut, places=4)
        self.assertAlmostEqual(obs.actual_dispatch.sum(), sum(contributions.values()), places=3)
        restored_obs = self.env.observation_space.from_vect(obs.to_vect())
        np.testing.assert_array_equal(restored_obs.load_p_cut, obs.load_p_cut)

    def test_large_cut_is_capped_and_only_applies_for_the_step(self):
        (baseline_p, _), (baseline_after_p, baseline_after_q) = self._baseline_steps(2)
        load_id = int(np.argmin(baseline_p))
        load_before = float(baseline_p[load_id])
        action = self.env.action_space({"load_p_cut_target": [(load_id, load_before + 1.0)]})

        obs, _, done, info = self.env.step(action)

        self.assertFalse(done, info["exception"])
        self.assertGreaterEqual(obs.load_p[load_id], -1e-6)
        self.assertAlmostEqual(obs.load_p_cut[load_id], load_before, places=4)
        self.assertAlmostEqual(obs.load_p[load_id], 0.0, places=4)

        next_obs, _, done, info = self.env.step(self.env.action_space({}))
        self.assertFalse(done, info["exception"])
        self.assertTrue(np.allclose(next_obs.load_p_cut, 0.0))
        np.testing.assert_allclose(next_obs.load_p, baseline_after_p, atol=1e-4)
        np.testing.assert_allclose(next_obs.load_q, baseline_after_q, atol=1e-4)

    def test_cut_is_restored_when_chronics_omit_load_values(self):
        baseline = self.env.copy()

        def omit_load_values_after_first_step(env):
            original_update_actions = env._update_actions

            def update_actions():
                env_modification, prod_v_chronics = original_update_actions()
                if env.nb_time_step >= 1:
                    for key in ("load_p", "load_q"):
                        if key in env_modification._dict_inj:
                            env_modification._dict_inj[key][:] = np.nan
                return env_modification, prod_v_chronics

            env._update_actions = update_actions

        omit_load_values_after_first_step(self.env)
        omit_load_values_after_first_step(baseline)
        load_id = int(np.argmax(self.obs.load_p))
        cut_action = self.env.action_space(
            {"load_p_cut_target": [(load_id, 1.0)]}
        )
        cut_obs, _, done, info = self.env.step(cut_action)
        self.assertFalse(done, info["exception"])
        self.assertAlmostEqual(cut_obs.load_p_cut[load_id], 1.0, places=4)

        _, _, done, info = baseline.step(baseline.action_space({}))
        self.assertFalse(done, info["exception"])
        restored_obs, _, done, info = self.env.step(self.env.action_space({}))
        self.assertFalse(done, info["exception"])
        baseline_obs, _, done, info = baseline.step(baseline.action_space({}))
        self.assertFalse(done, info["exception"])

        np.testing.assert_allclose(restored_obs.load_p, baseline_obs.load_p, atol=1e-4)
        np.testing.assert_allclose(restored_obs.load_q, baseline_obs.load_q, atol=1e-4)
        self.assertTrue(np.allclose(restored_obs.load_p_cut, 0.0))
        baseline.close()

    def test_cut_is_ignored_for_a_detached_load(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            env = grid2op.make(
                "educ_case14_storage",
                test=True,
                allow_detachment=True,
                action_class=PlayableActionWithLoadQ,
                observation_class=CompleteObservation,
                redispatch_solver=DefaultRedispatchSolver(),
                _add_to_name=f"{type(self).__name__}_detached",
            )
            control = env.copy()
        try:
            obs = env.reset(seed=0, options={"time serie id": 1})
            control.reset(seed=0, options={"time serie id": 1})
            load_id = 0
            detach_action = env.action_space(
                {"set_bus": {"loads_id": [(load_id, -1)]}}
            )
            obs, _, done, info = env.step(detach_action)
            control_obs, _, control_done, control_info = control.step(
                control.action_space({"set_bus": {"loads_id": [(load_id, -1)]}})
            )
            self.assertFalse(done, info["exception"])
            self.assertFalse(control_done, control_info["exception"])
            self.assertTrue(obs.load_detached[load_id])

            obs, _, done, info = env.step(
                env.action_space({"load_p_cut_target": [(load_id, 1.0)]})
            )
            control_obs, _, control_done, control_info = control.step(
                control.action_space({})
            )
            self.assertFalse(done, info["exception"])
            self.assertFalse(control_done, control_info["exception"])
            self.assertAlmostEqual(obs.load_p_cut[load_id], 0.0, places=6)
            np.testing.assert_allclose(obs.load_p, control_obs.load_p, atol=1e-4)
            np.testing.assert_allclose(obs.load_q, control_obs.load_q, atol=1e-4)
            np.testing.assert_allclose(
                obs.actual_dispatch, control_obs.actual_dispatch, atol=1e-4
            )
        finally:
            env.close()
            control.close()

    def test_cut_is_canceled_when_redispatch_validation_rejects_action(self):
        baseline = self.env.copy()
        gen_id = int(np.flatnonzero(self.env.gen_redispatchable)[0])
        load_id = int(np.argmax(self.obs.load_p))
        original_prepare_redisp = self.env._prepare_redisp

        def reject_redispatch(action, new_p, already_modified_gen):
            if action._modif_redispatch:
                self.env._target_dispatch[:] -= action._redispatch
                return True, IllegalRedispatching("forced validation rejection"), []
            return original_prepare_redisp(action, new_p, already_modified_gen)

        self.env._prepare_redisp = reject_redispatch
        action = self.env.action_space(
            {
                "load_p_cut_target": [(load_id, 1.0)],
                "redispatch": [(gen_id, 0.1)],
            }
        )

        try:
            obs, _, done, info = self.env.step(action)
        finally:
            self.env._prepare_redisp = original_prepare_redisp
        baseline_obs, _, baseline_done, baseline_info = baseline.step(
            baseline.action_space({})
        )

        self.assertFalse(done, info["exception"])
        self.assertFalse(baseline_done, baseline_info["exception"])
        self.assertTrue(info["failed_redispatching"])
        self.assertTrue(np.allclose(obs.load_p_cut, 0.0))
        np.testing.assert_allclose(obs.load_p, baseline_obs.load_p, atol=1e-4)
        np.testing.assert_allclose(obs.load_q, baseline_obs.load_q, atol=1e-4)
        np.testing.assert_allclose(
            obs.actual_dispatch, baseline_obs.actual_dispatch, atol=1e-4
        )
        baseline.close()

    def test_cut_is_canceled_when_late_commitment_check_rejects_action(self):
        baseline = self.env.copy()
        load_id = int(np.argmax(self.obs.load_p))
        reactive_load_id = int(np.argmax(np.where(
            np.arange(type(self.env).n_load) == load_id,
            -np.inf,
            np.abs(self.obs.load_q),
        )))

        def omit_load_values_after_first_step(env):
            original_update_actions = env._update_actions

            def update_actions():
                env_modification, prod_v_chronics = original_update_actions()
                for key in ("load_p", "load_q"):
                    if key in env_modification._dict_inj:
                        env_modification._dict_inj[key][:] = np.nan
                return env_modification, prod_v_chronics

            env._update_actions = update_actions

        omit_load_values_after_first_step(self.env)
        omit_load_values_after_first_step(baseline)
        original_check = self.env._handle_updown_times

        def reject_cut_once(gen_up_before, redisp_act):
            if self.env._dispatch_state.load_p_cut.any():
                return IllegalRedispatching("forced late commitment rejection")
            return original_check(gen_up_before, redisp_act)

        self.env._handle_updown_times = reject_cut_once
        try:
            obs, _, done, info = self.env.step(
                self.env.action_space(
                    {
                        "load_p_cut_target": [(load_id, 1.0)],
                        "injection": {
                            "load_q": {
                                self.env.name_load[reactive_load_id]: 1.0
                            }
                        },
                    }
                )
            )
        finally:
            self.env._handle_updown_times = original_check
        baseline_obs, _, baseline_done, baseline_info = baseline.step(
            baseline.action_space({})
        )

        self.assertFalse(done, info["exception"])
        self.assertFalse(baseline_done, baseline_info["exception"])
        self.assertTrue(info["is_illegal_reco"])
        np.testing.assert_allclose(obs.load_p_cut, 0.0, atol=1e-6)
        np.testing.assert_allclose(obs.load_p, baseline_obs.load_p, atol=1e-4)
        np.testing.assert_allclose(obs.load_q, baseline_obs.load_q, atol=1e-4)
        np.testing.assert_allclose(
            obs.actual_dispatch, baseline_obs.actual_dispatch, atol=1e-4
        )
        np.testing.assert_array_equal(self.env._gen_uptime, baseline._gen_uptime)
        np.testing.assert_array_equal(self.env._gen_downtime, baseline._gen_downtime)
        baseline.close()

    def test_late_rejection_without_load_cut_does_not_replay_dispatch(self):
        original_check = self.env._handle_updown_times
        original_make_redisp = self.env._make_redisp
        make_redisp_calls = 0

        def reject_action(gen_up_before, redisp_act):
            return IllegalRedispatching("forced late rejection")

        def fail_replay(*args, **kwargs):
            nonlocal make_redisp_calls
            make_redisp_calls += 1
            if make_redisp_calls > 1:
                return False, IllegalRedispatching("unexpected no-op replay")
            return original_make_redisp(*args, **kwargs)

        self.env._handle_updown_times = reject_action
        self.env._make_redisp = fail_replay
        try:
            _, _, done, info = self.env.step(
                self.env.action_space({"set_storage": [(0, 1.0)]})
            )
        finally:
            self.env._handle_updown_times = original_check
            self.env._make_redisp = original_make_redisp

        self.assertFalse(done, info["exception"])
        self.assertTrue(info["is_illegal_reco"])
        self.assertEqual(make_redisp_calls, 1)

    def test_feasibility_guard_limits_storage_with_load_cut(self):
        params = self.env.parameters
        params.LIMIT_INFEASIBLE_CURTAILMENT_STORAGE_ACTION = True
        self.env.change_parameters(params)
        obs = self.env.reset(seed=0, options={"time serie id": 1})
        load_id = int(np.argmax(obs.load_p))
        action = self.env.action_space(
            {
                "load_p_cut_target": [(load_id, 20.0)],
                "set_storage": [(0, -5.0), (1, -10.0)],
            }
        )

        obs, _, done, info = self.env.step(action)

        self.assertFalse(done, info["exception"])
        self.assertAlmostEqual(obs.load_p_cut[load_id], 20.0, places=4)
        self.assertGreater(obs.storage_power.sum(), -15.0)

    def test_late_rejection_restores_detachment_and_dispatch(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            env = grid2op.make(
                "educ_case14_storage",
                test=True,
                allow_detachment=True,
                action_class=PlayableActionWithLoadQ,
                observation_class=CompleteObservation,
                redispatch_solver=DefaultRedispatchSolver(),
                _add_to_name=f"{type(self).__name__}_late_reject_detach",
            )
        baseline = env.copy()
        try:
            obs = env.reset(seed=0, options={"time serie id": 1})
            baseline.reset(seed=0, options={"time serie id": 1})
            cut_load_id = int(np.argmax(obs.load_p))
            detached_load_id = next(
                load_id
                for load_id in range(type(env).n_load)
                if load_id != cut_load_id
            )
            original_check = env._handle_updown_times

            def reject_cut_once(gen_up_before, redisp_act):
                if env._dispatch_state.load_p_cut.any():
                    return IllegalRedispatching("forced late commitment rejection")
                return original_check(gen_up_before, redisp_act)

            env._handle_updown_times = reject_cut_once
            try:
                rejected_obs, _, done, info = env.step(
                    env.action_space(
                        {
                            "load_p_cut_target": [(cut_load_id, 1.0)],
                            "set_bus": {
                                "loads_id": [(detached_load_id, -1)]
                            },
                        }
                    )
                )
            finally:
                env._handle_updown_times = original_check

            baseline_obs, _, baseline_done, baseline_info = baseline.step(
                baseline.action_space({})
            )

            self.assertFalse(done, info["exception"])
            self.assertFalse(baseline_done, baseline_info["exception"])
            self.assertTrue(info["is_illegal_reco"])
            self.assertFalse(rejected_obs.load_detached[detached_load_id])
            np.testing.assert_allclose(rejected_obs.load_p, baseline_obs.load_p, atol=1e-4)
            np.testing.assert_allclose(rejected_obs.load_q, baseline_obs.load_q, atol=1e-4)
            np.testing.assert_allclose(
                rejected_obs.actual_dispatch, baseline_obs.actual_dispatch, atol=1e-4
            )
        finally:
            env.close()
            baseline.close()

    def test_late_rejection_runs_noop_storage_transition(self):
        baseline = self.env.copy()
        storage_id = 0
        charge_action = self.env.action_space(
            {"set_storage": [(storage_id, 1.0)]}
        )
        charged_obs, _, done, info = self.env.step(charge_action)
        baseline_charged_obs, _, baseline_done, baseline_info = baseline.step(
            baseline.action_space({"set_storage": [(storage_id, 1.0)]})
        )
        self.assertFalse(done, info["exception"])
        self.assertFalse(baseline_done, baseline_info["exception"])
        self.assertAlmostEqual(charged_obs.storage_power[storage_id], 1.0)
        np.testing.assert_allclose(
            charged_obs.storage_charge, baseline_charged_obs.storage_charge, atol=1e-4
        )

        load_id = int(np.argmax(charged_obs.load_p))
        original_check = self.env._handle_updown_times

        def reject_cut_once(gen_up_before, redisp_act):
            if self.env._dispatch_state.load_p_cut.any():
                return IllegalRedispatching("forced late commitment rejection")
            return original_check(gen_up_before, redisp_act)

        self.env._handle_updown_times = reject_cut_once
        try:
            rejected_obs, _, done, info = self.env.step(
                self.env.action_space(
                    {"load_p_cut_target": [(load_id, 1.0)]}
                )
            )
        finally:
            self.env._handle_updown_times = original_check
        baseline_obs, _, baseline_done, baseline_info = baseline.step(
            baseline.action_space({})
        )

        self.assertFalse(done, info["exception"])
        self.assertFalse(baseline_done, baseline_info["exception"])
        self.assertTrue(info["is_illegal_reco"])
        np.testing.assert_allclose(
            rejected_obs.storage_power, baseline_obs.storage_power, atol=1e-4
        )
        np.testing.assert_allclose(
            rejected_obs.storage_charge, baseline_obs.storage_charge, atol=1e-4
        )
        np.testing.assert_allclose(
            rejected_obs.actual_dispatch, baseline_obs.actual_dispatch, atol=1e-4
        )
        baseline.close()

    def test_simulation_recovers_cut_when_forecast_omits_load_values(self):
        load_id = int(np.argmax(self.obs.load_p))
        cut_obs, _, done, info = self.env.step(
            self.env.action_space({"load_p_cut_target": [(load_id, 1.0)]})
        )
        self.assertFalse(done, info["exception"])
        expected_p = cut_obs.load_p.copy() + cut_obs.load_p_cut
        dispatch_state = cut_obs._env_internal_params["_dispatch_state"]
        expected_q = cut_obs.load_q.copy() + dispatch_state["load_q_cut"]

        timestamp, forecast = cut_obs._forecasted_inj[1]
        forecast = copy.deepcopy(forecast)
        forecast.setdefault("injection", {})["load_p"] = np.full(
            type(self.env).n_load, np.nan
        )
        forecast["injection"]["load_q"] = np.full(type(self.env).n_load, np.nan)
        cut_obs._forecasted_inj[1] = (timestamp, forecast)

        simulated, _, done, info = cut_obs.simulate(self.env.action_space({}))

        self.assertFalse(done, info["exception"])
        np.testing.assert_allclose(simulated.load_p, expected_p, atol=1e-4)
        np.testing.assert_allclose(simulated.load_q, expected_q, atol=1e-4)

    def test_simulator_restores_live_cut_and_resets_replaced_state(self):
        load_id = int(np.argmax(self.obs.load_p))
        live_cut_obs, _, done, info = self.env.step(
            self.env.action_space({"load_p_cut_target": [(load_id, 1.0)]})
        )
        self.assertFalse(done, info["exception"])
        live_simulator = live_cut_obs.get_simulator()
        live_recovery = live_simulator.predict(self.env.action_space({}))
        live_dispatch_state = live_cut_obs._env_internal_params["_dispatch_state"]
        np.testing.assert_allclose(
            live_recovery.current_obs.load_p,
            live_cut_obs.load_p + live_cut_obs.load_p_cut,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            live_recovery.current_obs.load_q,
            live_cut_obs.load_q + live_dispatch_state["load_q_cut"],
            atol=1e-4,
        )
        live_simulator.close()
        live_recovery.close()

        simulator = self.obs.get_simulator()
        cut_action = self.env.action_space(
            {"load_p_cut_target": [(load_id, 1.0)]}
        )
        cut_prediction = simulator.predict(cut_action)
        self.assertTrue(cut_prediction.converged)
        simulator.set_state(obs=cut_prediction.current_obs)
        replaced_cut_prediction = simulator.predict(self.env.action_space({}))
        self.assertTrue(replaced_cut_prediction.converged)
        cut_dispatch_state = cut_prediction.current_obs._env_internal_params[
            "_dispatch_state"
        ]
        np.testing.assert_allclose(
            replaced_cut_prediction.current_obs.load_p,
            cut_prediction.current_obs.load_p + cut_prediction.current_obs.load_p_cut,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            replaced_cut_prediction.current_obs.load_q,
            cut_prediction.current_obs.load_q + cut_dispatch_state["load_q_cut"],
            atol=1e-4,
        )
        simulator.set_state(obs=self.obs)
        fresh_prediction = simulator.predict(self.env.action_space({}))
        self.assertTrue(fresh_prediction.converged)
        np.testing.assert_allclose(
            fresh_prediction.current_obs.load_q, self.obs.load_q, atol=1e-4
        )

        new_load_p = self.obs.load_p.copy() + 0.5
        new_load_q = self.obs.load_q.copy() + 0.25
        simulator.set_state(
            new_load_p=new_load_p, new_load_q=new_load_q, do_powerflow=False
        )
        replaced_prediction = simulator.predict(self.env.action_space({}))
        self.assertTrue(replaced_prediction.converged)
        np.testing.assert_allclose(
            replaced_prediction.current_obs.load_p, new_load_p, atol=1e-4
        )
        np.testing.assert_allclose(
            replaced_prediction.current_obs.load_q, new_load_q, atol=1e-4
        )

        simulator.close()
        cut_prediction.close()
        replaced_cut_prediction.close()
        fresh_prediction.close()
        replaced_prediction.close()

    def test_simulator_respects_cut_and_detachment_topology(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            env = grid2op.make(
                "educ_case14_storage",
                test=True,
                allow_detachment=True,
                action_class=CompleteAction,
                observation_class=CompleteObservation,
                redispatch_solver=DefaultRedispatchSolver(),
                _add_to_name=f"{type(self).__name__}_simulator_detach",
            )
        try:
            obs = env.reset(seed=0, options={"time serie id": 1})
            load_id = int(np.argmax(obs.load_p))
            simulator = obs.get_simulator()
            connected = simulator.predict(
                env.action_space({"load_p_cut_target": [(load_id, 1.0)]})
            )
            self.assertTrue(connected.converged)
            self.assertAlmostEqual(connected.current_obs.load_p_cut[load_id], 1.0)
            connected.close()

            for topology_action in (
                {"set_bus": {"loads_id": [(load_id, -1)]}},
                {"detach_load": [load_id]},
            ):
                simulator.set_state(obs=obs)
                action = env.action_space(
                    {
                        "load_p_cut_target": [(load_id, 1.0)],
                        **topology_action,
                    }
                )
                predicted = simulator.predict(action)

                self.assertTrue(predicted.converged)
                self.assertEqual(
                    predicted.current_obs.topo_vect[
                        predicted.current_obs.load_pos_topo_vect[load_id]
                    ],
                    -1,
                )
                self.assertAlmostEqual(predicted.current_obs.load_p_cut[load_id], 0.0)
                predicted.close()

            simulator.close()
        finally:
            env.close()

    def test_forecast_and_simulator_apply_partial_load_cut(self):
        load_id = int(np.argmax(self.obs.load_p))
        action = self.env.action_space(
            {"load_p_cut_target": [(load_id, 1.0)]}
        )
        forecast, _, forecast_done, forecast_info = self.obs.simulate(action)
        self.assertFalse(forecast_done, forecast_info["exception"])
        self.assertAlmostEqual(forecast.load_p_cut[load_id], 1.0, places=4)
        self.assertLess(forecast.load_p[load_id], self.obs.load_p[load_id])
        self.assertLess(forecast.load_q[load_id], self.obs.load_q[load_id])

        simulator = self.obs.get_simulator()
        predicted = simulator.predict(action)
        self.assertTrue(predicted.converged)
        self.assertAlmostEqual(predicted.current_obs.load_p_cut[load_id], 1.0, places=4)
        self.assertLess(predicted.current_obs.load_p[load_id], self.obs.load_p[load_id])
        self.assertLess(predicted.current_obs.load_q[load_id], self.obs.load_q[load_id])

        recovered = predicted.predict(self.env.action_space({}))
        self.assertTrue(recovered.converged)
        np.testing.assert_allclose(
            recovered.current_obs.load_p, self.obs.load_p, atol=1e-4
        )
        np.testing.assert_allclose(
            recovered.current_obs.load_q, self.obs.load_q, atol=1e-4
        )
        predicted.close()
        recovered.close()
        simulator.close()

        negative_q = self.obs.load_q.copy()
        negative_q[load_id] *= -1.0
        negative_q_simulator = self.obs.get_simulator()
        negative_q_prediction = negative_q_simulator.predict(
            action, new_load_q=negative_q
        )
        expected_negative_q = negative_q[load_id] * (
            self.obs.load_p[load_id] - 1.0
        ) / self.obs.load_p[load_id]
        self.assertAlmostEqual(
            negative_q_prediction.current_obs.load_q[load_id],
            expected_negative_q,
            places=4,
        )
        negative_q_prediction.close()
        negative_q_simulator.close()

    def test_target_round_trips_and_copies(self):
        load_id = int(np.argmax(self.obs.load_p))
        action = self.env.action_space({"load_p_cut_target": [(load_id, 1.5)]})

        self.assertEqual(copy.deepcopy(action), action)
        self.assertEqual(self.env.action_space(action.as_dict()), action)
        self.assertEqual(self.env.action_space.from_vect(action.to_vect()), action)
        self.assertEqual(action.effect_on(load_id=load_id)["load_p_cut_target"], 1.5)
        self.assertTrue(action.get_types()[0])

        noop = self.env.action_space({})
        noop.to_vect()
        noop.load_p_cut_target = [(load_id, 1.5)]
        self.assertEqual(
            self.env.action_space.from_vect(noop.to_vect()).load_p_cut_target[load_id],
            1.5,
        )

        combined = self.env.action_space()
        combined.to_vect()
        combined += action
        self.assertEqual(combined, action)
        self.assertEqual(
            self.env.action_space.from_vect(combined.to_vect()).load_p_cut_target[load_id],
            1.5,
        )

    def test_partial_cut_rejects_absolute_reactive_setpoint_on_same_load(self):
        load_id = int(np.argmax(self.obs.load_p))
        action = self.env.action_space(
            {
                "load_p_cut_target": [(load_id, 1.0)],
                "injection": {"load_q": {self.env.name_load[load_id]: 0.0}},
            }
        )

        ambiguous, error = action.is_ambiguous()
        self.assertTrue(ambiguous)
        self.assertRegex(str(error), "absolute load_q injection")

    def test_legacy_vector_layouts_exclude_partial_load_cut(self):
        for compat_version in ("1.12.6", "1.12.5", GridObjects.BEFORE_COMPAT_VERSION):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                env = grid2op.make(
                    "educ_case14_storage",
                    test=True,
                    _compat_glop_version=compat_version,
                    _add_to_name=f"{type(self).__name__}_{compat_version}",
                )
            try:
                self.assertNotIn("_load_p_cut_target", env.action_space.subtype.attr_list_vect)
                self.assertNotIn("load_p_cut", env.observation_space.subtype.attr_list_vect)
                self.assertEqual(
                    env.action_space({}).to_vect().size,
                    env.action_space({}).size(),
                )
                obs = env.reset(seed=0, options={"time serie id": 1})
                self.assertEqual(obs.to_vect().size, env.observation_space.size())
            finally:
                env.close()

    def test_gym_action_space_round_trips_load_cut(self):
        try:
            from grid2op.gym_compat import GymActionSpace
        except ImportError:
            self.skipTest("Gym or Gymnasium is not installed")

        gym_space = GymActionSpace(self.env)
        load_id = int(np.argmax(self.obs.load_p))
        action = self.env.action_space(
            {"load_p_cut_target": [(load_id, 1.0)]}
        )
        gym_action = gym_space.to_gym(action)
        self.assertIn("load_p_cut_target", gym_action)
        self.assertTrue(
            gym_space.spaces["load_p_cut_target"].contains(
                gym_action["load_p_cut_target"]
            )
        )
        round_trip = gym_space.from_gym(gym_action)
        self.assertEqual(round_trip.load_p_cut_target[load_id], 1.0)

    def test_box_gym_load_cut(self):
        try:
            from grid2op.gym_compat import BoxGymActSpace, BoxGymObsSpace
        except ImportError:
            self.skipTest("Gym or Gymnasium is not installed")

        action_space = BoxGymActSpace(self.env.action_space, attr_to_keep=["load_p_cut_target"])
        values = np.zeros(self.env.n_load, dtype=np.float32)
        load_id = int(np.argmax(self.obs.load_p))
        values[load_id] = 1.0
        action = action_space.from_gym(values)
        self.assertEqual(action.load_p_cut_target[load_id], 1.0)
        obs, _, done, info = self.env.step(action)
        self.assertFalse(done, info["exception"])
        obs_space = BoxGymObsSpace(self.env.observation_space, attr_to_keep=["load_p_cut"])
        np.testing.assert_allclose(obs_space.to_gym(obs), obs.load_p_cut)


if __name__ == "__main__":
    unittest.main()
