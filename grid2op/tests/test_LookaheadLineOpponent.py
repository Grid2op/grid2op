# Copyright (c) 2019-2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import unittest
import warnings
from unittest.mock import patch

import numpy as np

import grid2op
from grid2op.Action import PlayableAction, PowerlineSetAction
from grid2op.Agent import RecoPowerlineAgent
from grid2op.Backend import PandaPowerBackend
from grid2op.Environment.protection import Protection
from grid2op.Environment.protection.protection_solver import rho_from_reference_limits
from grid2op.Exceptions import OpponentError
from grid2op.Parameters import Parameters
from grid2op.Opponent import BaseActionBudget, LookaheadLineOpponent, WeightedRandomOpponent

try:
    from lightsim2grid import LightSimBackend
except ImportError:
    LightSimBackend = None

# lines of l2rpn_case14_sandbox whose disconnection does not split the grid
LINES_ATTACKED = ["0_1_0", "0_4_1", "1_2_2", "1_3_3", "1_4_4", "3_4_6", "5_10_7", "8_9_10"]
LINE_IDS_CASE14 = [0, 1, 2, 3, 4, 6, 7, 10]  # their ids in l2rpn_case14_sandbox
ATTACK_PERIOD = 12
ATTACK_DURATION = 6



def _env_rho(backend, obs):
    """usage rates of the state of `backend` relative to the limits of the protections of the environment
    (stored in `obs`), not to the limits the backend read in its grid file"""
    return rho_from_reference_limits(backend.get_line_flow(), backend.get_line_flow_ex(),
                                      *obs._get_reference_limits())[2]


class _NoCopyBackend(PandaPowerBackend):
    """A backend that cannot be copied, so the observations can never build a simulator."""
    def copy(self):
        raise NotImplementedError()


def _make_env(name, opponent_class, kwargs_opponent, budget_per_ts=1.0, init_budget=100., **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        return grid2op.make("l2rpn_case14_sandbox",
                            test=True,
                            _add_to_name=name,
                            opponent_attack_cooldown=ATTACK_PERIOD,
                            opponent_attack_duration=ATTACK_DURATION,
                            opponent_budget_per_ts=budget_per_ts,
                            opponent_init_budget=init_budget,
                            opponent_action_class=PowerlineSetAction,
                            opponent_class=opponent_class,
                            opponent_budget_class=BaseActionBudget,
                            kwargs_opponent=kwargs_opponent,
                            **kwargs)


def _new_attacks(env, seed, nb_step=120):
    """Do nothing for at most `nb_step` steps. Return the (step, line id) of each new attack and the
    number of steps played."""
    env.seed(seed)
    env.reset()
    res = []
    step = 0
    for step in range(nb_step):
        _, _, done, info = env.step(env.action_space())
        line = info["opponent_attack_line"]
        if line is not None and info["opponent_attack_duration"] == ATTACK_DURATION:
            res.append((step, int(np.flatnonzero(line)[0])))
        if done:
            break
    return res, step


class TestOpponentInEnvironment(unittest.TestCase):
    def _run(self, opponent_class, extra, seed=1):
        kwargs = {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD, **extra}
        env = _make_env(f"{type(self).__name__}_{opponent_class.__name__}", opponent_class, kwargs)
        try:
            return _new_attacks(env, seed)
        finally:
            env.close()

    def _attack_steps(self, opponent_class, extra, seed):
        attacks, steps = self._run(opponent_class, extra, seed)
        return [step for step, _ in attacks], steps

    def _weighted_and_lookahead_steps(self, seed, independent_timing):
        extra = {"independent_timing": independent_timing}
        weighted, weighted_steps = self._attack_steps(
            WeightedRandomOpponent, {**extra, "rho_normalization": [1.0] * len(LINES_ATTACKED)}, seed)
        lookahead, lookahead_steps = self._attack_steps(LookaheadLineOpponent, extra, seed)
        horizon = min(weighted_steps, lookahead_steps)
        return [s for s in weighted if s <= horizon], [s for s in lookahead if s <= horizon]

    def test_same_attack_steps_for_different_line_choices(self):
        for seed in (0, 1, 3, 4):
            weighted, lookahead = self._weighted_and_lookahead_steps(seed, True)
            self.assertGreaterEqual(len(weighted), 1)
            self.assertEqual(weighted, lookahead, f"different attack steps with seed {seed}")
        # otherwise both use the same generator, and the steps differ (checks that the test can fail)
        shared = [self._weighted_and_lookahead_steps(seed, False) for seed in (0, 3, 4)]
        self.assertTrue(any(weighted != lookahead for weighted, lookahead in shared))

    def test_independent_timing_generator_is_rebuilt_at_reset(self):
        env = _make_env(f"{type(self).__name__}_reset", WeightedRandomOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD,
                         "independent_timing": True, "rho_normalization": [1.0] * len(LINES_ATTACKED)})
        try:
            def steps(seed):
                env.set_id(0)  # the same time series each time
                attacks, _ = _new_attacks(env, seed=seed)
                return [step for step, _ in attacks]
            first = steps(3)
            self.assertGreater(len(first), 0)
            self.assertEqual(steps(3), first)
            # and the seed matters: the first attack time (before any line choice could change the episode)
            self.assertGreater(len({steps(seed)[0] for seed in range(4)}), 1)
        finally:
            env.close()

    def test_default_draws_are_unchanged_while_waiting_for_budget(self):
        # with the default timing, WeightedRandomOpponent draws a line again at each step while it waits for
        # budget. The attacks and the next number of its generator below were obtained on dev_1.12.7, before
        # `independent_timing` and `_choose_attack` existed
        env = _make_env(f"{type(self).__name__}_draws", WeightedRandomOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD,
                         "rho_normalization": [0.5, 1., 2., 1., 1., 1., 0.7, 1.]},
                        budget_per_ts=0.1, init_budget=0.)
        try:
            attacks, _ = _new_attacks(env, seed=7, nb_step=300)
            next_number = int(env._opponent.space_prng.randint(10 ** 9))
        finally:
            env.close()
        self.assertEqual(attacks, [(60, 4), (120, 10), (180, 7)])
        self.assertEqual(next_number, 117432707)

    def test_opponent_simulations_are_not_counted_as_the_agent_ones(self):
        env = _make_env(f"{type(self).__name__}_counter", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD})
        try:
            attacks, _ = _new_attacks(env, seed=1)
            self.assertGreater(len(attacks), 0)
            self.assertEqual(env.nb_highres_called, 0)
        finally:
            env.close()

    def test_one_simulation_per_attack_while_waiting_for_budget(self):
        # the attack time comes long before the budget can pay for an attack: the attack is rejected
        # at each step until then, and the line chosen at the attack time must be kept meanwhile
        env = _make_env(f"{type(self).__name__}_budget", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD},
                        budget_per_ts=0.1, init_budget=0.)
        try:
            with patch.object(LookaheadLineOpponent, "_simulated_scores", autospec=True,
                              side_effect=LookaheadLineOpponent._simulated_scores) as scored:
                attacks, _ = _new_attacks(env, seed=1)
            self.assertGreater(len(attacks), 0)
            # one ranking per attack carried out, plus at most one for an attack still waiting at the end
            self.assertLessEqual(scored.call_count, len(attacks) + 1)
        finally:
            env.close()

    def test_agent_redispatching_does_not_break_the_step(self):
        # the action class of the attacks cannot redispatch, which must not matter
        for redispatch in ([(0, 1.0)], [(1, -3.0)], [(0, 1.0), (1, -1.0)]):
            env = _make_env(f"{type(self).__name__}_redisp", LookaheadLineOpponent,
                            {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD})
            try:
                env.seed(1)
                env.reset()
                attacked = False
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message="LookaheadLineOpponent")
                    for step in range(30):
                        act = env.action_space({"redispatch": redispatch}) if step == 0 else env.action_space()
                        _, _, done, info = env.step(act)
                        attacked = attacked or info["opponent_attack_line"] is not None
                        if done:
                            break
                self.assertTrue(attacked)
            finally:
                env.close()

    def test_new_attack_ranks_the_lines_again(self):
        env = _make_env(f"{type(self).__name__}_rank", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD})
        agent = RecoPowerlineAgent(env.action_space)
        try:
            env.seed(1)
            obs = env.reset()
            n_attack = 0
            with patch.object(LookaheadLineOpponent, "_simulated_scores", autospec=True,
                              side_effect=LookaheadLineOpponent._simulated_scores) as scored:
                for _ in range(200):
                    obs, _, done, info = env.step(agent.act(obs, 0.0, False))
                    n_attack += (info["opponent_attack_line"] is not None
                                 and info["opponent_attack_duration"] == ATTACK_DURATION)
                    if done:
                        break
            self.assertGreaterEqual(n_attack, 2)
            self.assertEqual(scored.call_count, n_attack)
        finally:
            env.close()

    def test_fallback_warns_at_most_once_per_episode(self):
        env = _make_env(f"{type(self).__name__}_warn", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD})
        try:
            env.deactivate_forecast()
            agent = RecoPowerlineAgent(env.action_space)
            for seed in (1, 2):
                env.seed(seed)
                obs = env.reset()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    n_attack = 0
                    for _ in range(200):
                        obs, _, done, info = env.step(agent.act(obs, 0.0, False))
                        n_attack += (info["opponent_attack_line"] is not None
                                     and info["opponent_attack_duration"] == ATTACK_DURATION)
                        if done:
                            break
                self.assertGreaterEqual(n_attack, 1)
                self.assertEqual(sum("LookaheadLineOpponent" in str(w.message) for w in caught), 1)
        finally:
            env.close()

    def test_one_backend_copy_per_decision(self):
        env = _make_env(f"{type(self).__name__}_copy", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD})
        try:
            env.seed(1)
            env.reset()
            # one listed line disconnected, which must not be simulated
            obs, _, done, _ = env.step(env.action_space({"set_line_status": [(LINE_IDS_CASE14[0], -1)]}))
            self.assertFalse(done)
            opp = env._opponent
            self.assertFalse(obs.line_status[opp._lines_ids].all())
            with patch.object(PandaPowerBackend, "copy_public", autospec=True,
                              side_effect=PandaPowerBackend.copy_public) as copied, \
                    patch.object(PandaPowerBackend, "runpf", autospec=True,
                                 side_effect=PandaPowerBackend.runpf) as runpf, \
                    patch.object(PandaPowerBackend, "close", autospec=True,
                                 side_effect=PandaPowerBackend.close) as closed:
                status = obs.line_status[opp._lines_ids]
                opp._choose_attack(obs, status)
            self.assertEqual(copied.call_count, 1)
            self.assertEqual(closed.call_count, 1)  # the copy does not outlive the decision
            # the one of `get_simulator`, the reference without attack, and one per candidate
            self.assertEqual(runpf.call_count, 2 + status.sum())
        finally:
            env.close()

    def _env_waiting_for_budget(self, name):
        """An environment where the opponent has chosen a line but cannot pay for the attack yet."""
        env = _make_env(f"{type(self).__name__}_{name}", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD},
                        budget_per_ts=0.1, init_budget=0.)
        env.seed(1)
        env.reset()
        for _ in range(30):
            _, _, done, info = env.step(env.action_space())
            self.assertFalse(done)
            self.assertIsNone(info["opponent_attack_line"])
        self.assertIsNotNone(env._opponent._pending_position)
        return env

    @staticmethod
    def _first_attack(env, nb_step=60):
        for step in range(nb_step):
            _, _, done, info = env.step(env.action_space())
            line = info["opponent_attack_line"]
            if line is not None:
                return step, int(np.flatnonzero(line)[0])
            if done:
                break
        return None

    def test_copy_keeps_the_line_chosen_while_waiting_for_budget(self):
        env = self._env_waiting_for_budget("copy_wait")
        env_cpy = None
        try:
            chosen = int(env._opponent._lines_ids[env._opponent._pending_position])
            env_cpy = env.copy()
            with patch.object(LookaheadLineOpponent, "_simulated_scores", autospec=True,
                              side_effect=LookaheadLineOpponent._simulated_scores) as scored:
                first = self._first_attack(env)
                first_cpy = self._first_attack(env_cpy)
            self.assertIsNotNone(first)
            self.assertEqual(first, first_cpy)
            self.assertEqual(first[1], chosen)
            self.assertEqual(scored.call_count, 0)
        finally:
            env.close()
            if env_cpy is not None:
                env_cpy.close()

    def test_copy_keeps_the_dc_setting_and_the_warning_state(self):
        param = Parameters()
        param.ENV_DC = True
        env = _make_env(f"{type(self).__name__}_copy_state", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD}, param=param)
        env_cpy = None
        try:
            env.deactivate_forecast()
            env.seed(1)
            env.reset()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertIsNotNone(self._first_attack(env))
            self.assertTrue(env._opponent._warned_no_simulator)
            env_cpy = env.copy()
            self.assertTrue(env_cpy._opponent._is_dc)
            self.assertTrue(env_cpy._opponent._warned_no_simulator)
        finally:
            env.close()
            if env_cpy is not None:
                env_cpy.close()

    def test_reset_forgets_the_line_chosen_while_waiting_for_budget(self):
        env = self._env_waiting_for_budget("reset_wait")
        try:
            env.reset()
            self.assertIsNone(env._opponent._pending_position)
        finally:
            env.close()

    def test_chooses_again_if_the_line_is_disconnected_while_waiting_for_budget(self):
        env = self._env_waiting_for_budget("disc_wait")
        try:
            chosen = int(env._opponent._lines_ids[env._opponent._pending_position])
            with patch.object(LookaheadLineOpponent, "_simulated_scores", autospec=True,
                              side_effect=LookaheadLineOpponent._simulated_scores) as scored:
                obs, _, done, _ = env.step(env.action_space({"set_line_status": [(chosen, -1)]}))
                self.assertFalse(done)
                self.assertFalse(obs.line_status[chosen])
                first = self._first_attack(env)
            self.assertIsNotNone(first)
            self.assertNotEqual(first[1], chosen)
            # the new line is kept in turn: it is ranked once, not at every step
            self.assertEqual(scored.call_count, 1)
        finally:
            env.close()

    def test_no_simulator_falls_back_to_the_most_loaded_line(self):
        env = _make_env(f"{type(self).__name__}_nosim", LookaheadLineOpponent,
                        {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD})
        line_ids = [int(np.flatnonzero(env.name_line == name)[0]) for name in LINES_ATTACKED]
        try:
            env.deactivate_forecast()
            env.seed(1)
            obs = env.reset()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(60):
                    prev_obs = obs
                    obs, _, done, info = env.step(env.action_space())
                    line = info["opponent_attack_line"]
                    if line is not None and info["opponent_attack_duration"] == ATTACK_DURATION:
                        connected = [l_id for l_id in line_ids if prev_obs.line_status[l_id]]
                        expected = connected[int(np.argmax(prev_obs.rho[connected]))]
                        self.assertEqual(int(np.flatnonzero(line)[0]), expected)
                        break
                    self.assertFalse(done)
                else:
                    self.fail("no attack happened")
            # the warning says how to get the ranking back
            self.assertTrue(any("LookaheadLineOpponent" in str(w.message) and "reactivate_forecast" in str(w.message)
                                for w in caught))
        finally:
            env.close()

    def test_copy_keeps_the_timing_state(self):
        kwargs = {"lines_attacked": LINES_ATTACKED, "attack_period": ATTACK_PERIOD, "independent_timing": True,
                  "rho_normalization": [1.0] * len(LINES_ATTACKED)}
        env = _make_env(f"{type(self).__name__}_copy", WeightedRandomOpponent, kwargs)
        env_cpy = None
        try:
            env.seed(3)
            env.reset()
            for _ in range(5):
                env.step(env.action_space())
            env_cpy = env.copy()
            res, res_cpy = [], []
            for _ in range(60):
                _, _, done, info = env.step(env.action_space())
                _, _, done_cpy, info_cpy = env_cpy.step(env_cpy.action_space())
                res.append(info["opponent_attack_line"] is not None)
                res_cpy.append(info_cpy["opponent_attack_line"] is not None)
                self.assertEqual(done, done_cpy)
                if done:
                    break
            self.assertEqual(res, res_cpy)
        finally:
            env.close()
            if env_cpy is not None:
                env_cpy.close()


class TestLookaheadChoice(unittest.TestCase):
    def setUp(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.env = grid2op.make("l2rpn_case14_sandbox", test=True, _add_to_name=type(self).__name__)
        self.obs = self.env.reset(seed=0, options={"time serie id": 0})
        self.line_ids = [int(np.flatnonzero(self.env.name_line == name)[0]) for name in LINES_ATTACKED]

    def tearDown(self) -> None:
        self.env.close()

    def _opponent(self):
        opp = LookaheadLineOpponent(self.env.action_space)
        opp.init(self.env, lines_attacked=LINES_ATTACKED)
        opp.seed(0)
        opp.reset(0.)
        return opp

    @staticmethod
    def _attacked_line(attack):
        return int(np.flatnonzero(attack.line_set_status == -1)[0])

    def _expected_line(self, obs):
        """The connected listed line whose disconnection on a copy of the environment backend (at the state of
        `obs`) gives the highest max rho, the first listed one on ties."""
        best, best_score = None, -np.inf
        for l_id in self.line_ids:
            if not obs.line_status[l_id]:
                continue
            backend = self.env.backend.copy_public()
            try:
                backend._disconnect_line(l_id)
                converged, _ = backend.runpf()
                score = float(np.max(_env_rho(backend, obs))) if converged else np.inf
            finally:
                backend.close()
            if best is None or score > best_score:
                best, best_score = l_id, score
        return best

    def test_rho_uses_the_limits_of_the_environment(self):
        # the usage rates are relative to the limits of the protections of the environment (here built from the
        # thermal limits of its config.py), not to the limits the backend read in its grid file
        self.assertFalse(np.allclose(self.env.backend.get_thermal_limit(), self.env.get_thermal_limit()))
        opp = self._opponent()
        simulator = self.obs.get_simulator()
        self.addCleanup(simulator.close)
        rho = opp._rho_after(simulator.backend, self.obs, None)
        self.assertLess(np.abs(rho - self.obs.rho).max(), 1e-5)

        # same with custom protections, one of them on the "ex" side
        th = self.env.get_thermal_limit()
        l_ex = self.line_ids[0]
        protections = [Protection(line_id=l_id, side="or", limit=float(1.5 * th[l_id]), delay=2)
                       for l_id in range(type(self.env).n_line)]
        protections.append(Protection(line_id=l_ex, side="ex", limit=float(0.5 * th[l_ex]), delay=2))
        self.env.set_protections(protections)
        obs = self.env.reset(seed=0, options={"time serie id": 0})
        self.assertGreater(obs.rho_ex[l_ex], obs.rho_or[l_ex])
        simulator = obs.get_simulator()
        self.addCleanup(simulator.close)
        rho = opp._rho_after(simulator.backend, obs, None)
        self.assertLess(np.abs(rho - obs.rho).max(), 1e-5)

    def test_picks_the_line_with_the_highest_simulated_rho(self):
        opp = self._opponent()
        status = self.obs.line_status[opp._lines_ids]
        self.assertEqual(self._attacked_line(opp._choose_attack(self.obs, status)), self._expected_line(self.obs))

    def test_skips_disconnected_lines(self):
        opp = self._opponent()
        best = self._expected_line(self.obs)
        obs, *_ = self.env.step(self.env.action_space({"set_line_status": [(best, -1)]}))
        self.assertFalse(obs.line_status[best])
        chosen = self._attacked_line(opp._choose_attack(obs, obs.line_status[opp._lines_ids]))
        self.assertNotEqual(chosen, best)
        self.assertEqual(chosen, self._expected_line(obs))

    def _stubbed(self, scores, reference_converges=True, reference_rho=0.0):
        """Replace the power flows: the disconnection of line `l` gives a max rho of `scores[l]` (``None``: does
        not converge). The power flow without attack converges if `reference_converges`, with all its usage
        rates equal to `reference_rho`."""
        n_line = self.env.n_line

        def rho_after(backend, observation, attack, is_dc=False):
            if attack is None:
                return np.full(n_line, reference_rho) if reference_converges else None
            value = scores[int(np.flatnonzero(attack.line_set_status == -1)[0])]
            return None if value is None else np.full(n_line, value)

        return patch.object(LookaheadLineOpponent, "_rho_after", side_effect=rho_after)

    def test_a_diverging_power_flow_is_the_strongest_attack(self):
        opp = self._opponent()
        scores = {l_id: 0.5 for l_id in self.line_ids}
        scores[self.line_ids[3]] = None
        status = self.obs.line_status[opp._lines_ids]
        with self._stubbed(scores):
            self.assertEqual(self._attacked_line(opp._choose_attack(self.obs, status)), self.line_ids[3])

    def _choose_with_scores(self, opp, scores, reference_converges=True, reference_rho=0.0):
        status = self.obs.line_status[opp._lines_ids]
        with self._stubbed(scores, reference_converges, reference_rho):
            return self._attacked_line(opp._choose_attack(self.obs, status))

    def test_choose_attack_receives_the_agent_and_environment_actions(self):
        agent_action, env_action = self.env.action_space(), self.env.action_space()
        opponents = [self._opponent(), WeightedRandomOpponent(self.env.action_space)]
        opponents[1].init(self.env, lines_attacked=LINES_ATTACKED, rho_normalization=[1.0] * len(LINES_ATTACKED))
        opponents[1].seed(0)
        opponents[1].reset(0.)
        for opp in opponents:
            opp._next_attack_time = 1
            with patch.object(opp, "_choose_attack", return_value=None) as hook:
                opp.attack(self.obs, agent_action, env_action, 0., False)
            hook.assert_called_once()
            self.assertIs(hook.call_args.args[2], agent_action)
            self.assertIs(hook.call_args.args[3], env_action)

    def test_ties_go_to_the_first_listed_line(self):
        opp = self._opponent()
        scores = {l_id: 0.5 for l_id in self.line_ids}
        self.assertEqual(self._choose_with_scores(opp, scores), self.line_ids[0])
        # a later line with a higher score does
        scores[self.line_ids[2]] = 0.5 + 1e-6
        self.assertEqual(self._choose_with_scores(opp, scores), self.line_ids[2])

    def test_choice_uses_no_random_number(self):
        opp = self._opponent()
        before = opp.space_prng.get_state()
        opp._choose_attack(self.obs, self.obs.line_status[opp._lines_ids])
        after = opp.space_prng.get_state()
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(before[2], after[2])

    def _most_loaded_line(self, obs):
        return self.line_ids[int(np.argmax(obs.rho[self.line_ids]))]

    def test_reference_failure_falls_back_to_the_most_loaded_line(self):
        # if even the power flow without attack fails, the failures do not come from the attacks
        opp = self._opponent()
        expected = self._most_loaded_line(self.obs)
        self.assertNotEqual(expected, self.line_ids[0])  # otherwise "first line" would also pass
        scores = {l_id: None for l_id in self.line_ids}
        with self.assertWarns(UserWarning):
            self.assertEqual(self._choose_with_scores(opp, scores, reference_converges=False), expected)
        # same when the reference converges but gives non-finite usage rates
        opp.reset(0.)  # the warning is given once per episode
        scores = {l_id: np.nan for l_id in self.line_ids}
        with self.assertWarns(UserWarning):
            self.assertEqual(self._choose_with_scores(opp, scores, reference_rho=np.nan), expected)

    def test_non_finite_rho_is_the_strongest_attack(self):
        opp = self._opponent()
        scores = {l_id: 0.5 for l_id in self.line_ids}
        scores[self.line_ids[0]] = np.nan
        scores[self.line_ids[4]] = 0.9
        self.assertEqual(self._choose_with_scores(opp, scores), self.line_ids[0])
        # the first line would also win with a NaN score, so check that the score itself is inf
        status = self.obs.line_status[opp._lines_ids]
        with self._stubbed(scores):
            self.assertEqual(opp._simulated_scores(self.obs, status)[0], np.inf)
        scores[self.line_ids[0]] = 0.5
        scores[self.line_ids[6]] = np.nan
        self.assertEqual(self._choose_with_scores(opp, scores), self.line_ids[6])

    def test_scores_match_a_fresh_simulator_per_candidate(self):
        # the opponent reuses one backend for all candidates; it must give the same numbers as a fresh
        # simulator per candidate
        opp = self._opponent()
        obs = self.obs
        for _ in range(3):
            status = obs.line_status[opp._lines_ids]
            scores = opp._simulated_scores(obs, status)
            for position, l_id in enumerate(self.line_ids):
                attack = self.env.action_space({"set_line_status": [(l_id, -1)]})
                fresh = obs.get_simulator()
                rho = opp._rho_after(fresh.backend, obs, attack)
                fresh.close()
                expected = np.inf if rho is None else float(np.max(rho))
                self.assertAlmostEqual(scores[position], expected, places=6)
                # and, on a grid without redispatching, storage or second busbar, the same as `predict`
                simulator = obs.get_simulator()
                res = simulator.predict(act=attack, do_copy=True)
                predicted = float(np.max(res.current_obs.rho)) if res.converged else np.inf
                res.close()
                simulator.close()
                self.assertAlmostEqual(expected, predicted, places=5)
            obs, *_ = self.env.step(self.env.action_space())

    def test_no_simulator_warns_and_uses_the_most_loaded_line(self):
        opp = self._opponent()
        self.env.deactivate_forecast()
        obs = self.env.reset(seed=0, options={"time serie id": 0})
        with self.assertWarns(UserWarning):
            chosen = self._attacked_line(opp._choose_attack(obs, obs.line_status[opp._lines_ids]))
        self.assertEqual(chosen, self._most_loaded_line(obs))

    def _assert_error_at_creation(self, name, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with self.assertRaises(OpponentError):
                grid2op.make("l2rpn_case14_sandbox", test=True,
                             _add_to_name=f"{type(self).__name__}_{name}",
                             opponent_class=LookaheadLineOpponent,
                             opponent_action_class=PowerlineSetAction,
                             opponent_budget_class=BaseActionBudget,
                             kwargs_opponent={"lines_attacked": LINES_ATTACKED}, **kwargs)

    def test_error_at_creation_when_no_simulator_can_ever_be_built(self):
        self._assert_error_at_creation("nocopy", backend=_NoCopyBackend())

    def test_error_at_creation_when_the_observation_backend_cannot_be_copied(self):
        self._assert_error_at_creation("nocopyobs", observation_backend_class=_NoCopyBackend)

    def test_fallback_scores_treat_a_non_finite_rho_as_the_highest(self):
        opp = self._opponent()
        self.env.deactivate_forecast()  # no simulator: the most loaded line is attacked
        obs = self.env.reset(seed=0, options={"time serie id": 0})
        obs.rho[self.line_ids[3]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(self._attacked_line(opp._choose_attack(obs, obs.line_status[opp._lines_ids])),
                             self.line_ids[3])

    def test_reference_matches_the_observation(self):
        # the power flow without attack must give the observed usage rates, whatever the agent did: storage,
        # redispatching, curtailment, a second busbar, a disconnected line, or a simulation of its own
        sto = "set_storage"
        cases = [{}, {sto: [(0, 4.), (1, 5.)]}, {"redispatch": [(0, 3.)]}, {"curtail": [(2, .02), (3, .02)]},
                 {"set_bus": {"substations_id": [(1, [1, 2, 1, 2, 1, 2])]}},
                 {"set_bus": {"substations_id": [(4, [1, 2, 1, 2, 1])]}, sto: [(1, 3.)]},
                 {"set_line_status": [(6, -1)]}]
        for backend_class in (PandaPowerBackend, LightSimBackend):
            if backend_class is None:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                env = grid2op.make("educ_case14_storage", test=True, backend=backend_class(),
                                   _add_to_name=f"{type(self).__name__}_ref", action_class=PlayableAction)
            try:
                param = env.parameters
                param.NO_OVERFLOW_DISCONNECTION = True
                env.change_parameters(param)
                opp = LookaheadLineOpponent(env.action_space)
                opp.init(env, lines_attacked=["0_1_0", "1_3_3"])
                for case in cases:
                    obs = env.reset(seed=0, options={"time serie id": 0})
                    obs.simulate(env.action_space({sto: [(0, -4.), (1, 8.)]}))  # must leave no trace
                    obs, _, done, info = env.step(env.action_space(case))
                    self.assertFalse(done or info["exception"], case)
                    simulator = obs.get_simulator()
                    self.addCleanup(simulator.close)
                    rho = opp._rho_after(simulator.backend, obs, None)
                    self.assertIsNotNone(rho, case)
                    self.assertLess(np.abs(rho - obs.rho).max(), 1e-5, f"{backend_class.__name__} {case}")
                    # and each candidate is that state with one line disconnected (the environment backend is
                    # at the state of the observation)
                    for position, l_id in enumerate(opp._lines_ids):
                        rho = opp._rho_after(simulator.backend, obs, opp._attacks[position])
                        expected = env.backend.copy_public()
                        try:
                            expected._disconnect_line(int(l_id))
                            converged, _ = expected.runpf()
                            self.assertEqual(rho is None, not converged, case)
                            if converged:
                                self.assertLess(np.abs(rho - _env_rho(expected, obs)).max(), 1e-5,
                                                f"{backend_class.__name__} {case} line {l_id}")
                        finally:
                            expected.close()
            finally:
                env.close()

    def test_renewable_above_its_pmax_does_not_stop_the_ranking(self):
        # in this test copy (mix "x2.5", time series "001"), some renewables produce above their pmax at the
        # first step, which made the simulator curtail and redispatch them
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            multi_mix = grid2op.make("l2rpn_neurips_2020_track2", test=True, _add_to_name=type(self).__name__)
        env = multi_mix["x2.5"]
        try:
            obs = env.reset(seed=0, options={"time serie id": "001"})
            renewable = type(obs).gen_renewable
            self.assertTrue(np.any(obs.gen_p[renewable] > type(obs).gen_pmax[renewable]))
            opp = LookaheadLineOpponent(env.action_space)
            opp.init(env, lines_attacked=[str(name) for name in env.name_line[:12]])
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="LookaheadLineOpponent")
                self.assertIsNotNone(opp._simulated_scores(obs, obs.line_status[opp._lines_ids]))
            simulator = obs.get_simulator()
            rho = opp._rho_after(simulator.backend, obs, None)
            simulator.close()
            self.assertLess(np.abs(rho - obs.rho).max(), 1e-5)
        finally:
            multi_mix.close()

    def test_dc_environment_ranks_on_dc_power_flows(self):
        param = Parameters()
        param.ENV_DC = True
        for backend_class in (PandaPowerBackend, LightSimBackend):
            if backend_class is None:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                env = grid2op.make("l2rpn_case14_sandbox", test=True, backend=backend_class(), param=param,
                                   _add_to_name=f"{type(self).__name__}_dc")
            try:
                obs = env.reset(seed=0, options={"time serie id": 0})
                opp = LookaheadLineOpponent(env.action_space)
                opp.init(env, lines_attacked=LINES_ATTACKED)
                simulator = obs.get_simulator()
                rho = opp._rho_after(simulator.backend, obs, None, opp._is_dc)
                self.assertLess(np.abs(rho - obs.rho).max(), 1e-5, backend_class.__name__)
                simulator.close()
                # each candidate too: disconnect the line on a copy of the backend and run a DC power flow
                scores = opp._simulated_scores(obs, obs.line_status[opp._lines_ids])
                for position, l_id in enumerate(opp._lines_ids):
                    expected = env.backend.copy_public()
                    try:
                        expected._disconnect_line(int(l_id))
                        converged, _ = expected.runpf(is_dc=True)
                        value = float(np.max(_env_rho(expected, obs))) if converged else np.inf
                        self.assertAlmostEqual(scores[position], value, delta=1e-5,
                                               msg=f"{backend_class.__name__} line {l_id}")
                    finally:
                        expected.close()
            finally:
                env.close()

    def test_rho_normalization_is_ignored_with_a_warning(self):
        opp = LookaheadLineOpponent(self.env.action_space)
        with self.assertWarns(UserWarning):
            opp.init(self.env, lines_attacked=LINES_ATTACKED, rho_normalization=[0.5] * len(LINES_ATTACKED))
        self.assertTrue(np.all(opp._rho_normalization == 1.0))


if __name__ == "__main__":
    unittest.main()
