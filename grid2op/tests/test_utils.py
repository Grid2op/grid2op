# Copyright (c) 2019-2020, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import copy
import json
import os
import re
from hashlib import blake2b
from unittest.mock import patch
import numpy as np

from grid2op.tests.helper_path_test import HelperTests, PATH_CHRONICS, data_test_dir, PATH_DATA_TEST
import unittest

PATH_ADN_CHRONICS_FOLDER = os.path.abspath(
    os.path.join(PATH_CHRONICS, "test_multi_chronics")
)
PATH_PREVIOUS_RUNNER = os.path.join(data_test_dir, "runner_data")

from grid2op.Reward import L2RPNSandBoxScore
import grid2op
from grid2op.dtypes import dt_float
from grid2op.Agent import DoNothingAgent, RecoPowerlineAgent
from grid2op.utils import EpisodeStatistics, ScoreL2RPN2020, ScoreICAPS2021
from grid2op.Parameters import Parameters

import warnings


class TestEpisodeStatistics(HelperTests, unittest.TestCase):
    """test teh grid2op.utils.EpisodeStatistics"""

    def test_read(self):
        """test that i can read the data stored"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                obs = env.reset()
                stats = EpisodeStatistics(env)
                aor_, ids_ = stats.get("a_or")
                assert aor_.shape == (7930, 8)
                assert np.max(ids_) == 19
                assert ids_.shape == (7930, 1)
                assert self.compare_vect(
                    np.mean(aor_, axis=0),
                    np.array(
                        [
                            351.6208,
                            153.674,
                            91.057,
                            80.47367,
                            351.93213,
                            89.18627,
                            89.18627,
                            74.77638,
                        ],
                        dtype=dt_float,
                    ),
                )

    def test_compute_erase(self):
        """test that i can compute and erase the results afterwards"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                stats = EpisodeStatistics(env, "test")
                stats.compute(nb_scenario=1, max_step=10, pbar=False)
                # the file have been created
                assert os.path.exists(
                    os.path.join(env.get_path_env(), stats.get_name_dir("test"))
                )
                # i can access it
                aor_, ids_ = stats.get("a_or")
                assert aor_.shape == (11, 8)
                # i can clear the data of individual episode
                stats.clear_episode_data()
                assert not os.path.exists(
                    os.path.join(env.get_path_env(), stats.get_name_dir("test"), "00")
                )
                # i can clear everything
                stats.clear_all()
                assert not os.path.exists(
                    os.path.join(env.get_path_env(), stats.get_name_dir("test"))
                )

    def test_compute_with_score(self):
        """test that i can compute and erase the results afterwards"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                stats = EpisodeStatistics(env, "test")
                stats.compute(
                    nb_scenario=2,
                    max_step=10,
                    pbar=False,
                    scores_func=L2RPNSandBoxScore,
                )
                # i can access it
                scores, ids_ = stats.get(EpisodeStatistics.SCORES)
                assert scores.shape == (20,), "error on the score shape"
                assert ids_.shape == (20, 1), "error on the ids shape"

                scores, ids_ = stats.get("scores")
                assert scores.shape == (20,), "error on the score shape"
                assert ids_.shape == (20, 1), "error on the ids shape"
                # i can clear everything
                stats.clear_all()
                assert not os.path.exists(
                    os.path.join(env.get_path_env(), stats.get_name_dir("test"))
                )

    def test_compute_without_score(self):
        """test that i can compute and erase the results afterwards"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                stats = EpisodeStatistics(env, "test")
                stats.compute(nb_scenario=2, max_step=10, pbar=False)
                # i can access it
                prods, ids_ = stats.get("prod_p")
                assert prods.shape == (22, 2), "error on the prods shape"
                assert ids_.shape == (22, 1), "error on the ids shape"
                with self.assertRaises(RuntimeError):
                    scores, ids_ = stats.get("scores")

                # i can clear everything
                stats.clear_all()
                assert not os.path.exists(
                    os.path.join(env.get_path_env(), stats.get_name_dir("test"))
                )


class TestL2RPNSCORE(HelperTests, unittest.TestCase):
    """test teh grid2op.utils.EpisodeStatistics"""

    def test_can_compute(self):
        """test that i can initialize the score and then delete the statistics"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=4, verbose=0, max_step=50)

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                       EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

    def test_donothing_0(self):
        """test that do nothing has a score of 0.00"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=4, verbose=0, max_step=20)

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                my_agent = DoNothingAgent(env.action_space)
                my_scores, *_ = scores.get(my_agent)
                assert np.max(np.abs(my_scores)) <= self.tol_one

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

    def test_modif_max_step_decrease(self):
        """
        test that i can modify the max step by decreaseing it (and in that case it does not trigger a recomputation
        of the statistics)
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=15)

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                my_agent = DoNothingAgent(env.action_space)
                my_scores, *_ = scores.get(my_agent)
                assert (
                    np.max(np.abs(my_scores)) <= self.tol_one
                ), "error for the first do nothing"

                scores2 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=10)
                assert not scores2._recomputed_dn
                assert not scores2._recomputed_no_ov_rp
                my_agent = DoNothingAgent(env.action_space)
                my_scores2, *_ = scores2.get(my_agent)
                assert (
                    np.max(np.abs(my_scores2)) <= self.tol_one
                ), "error for the second do nothing"

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

    def test_modif_max_step_increase(self):
        """test that i can modify the max step (and that if I increase it it does trigger a recomputation)"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5)

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                my_agent = DoNothingAgent(env.action_space)
                my_scores, *_ = scores.get(my_agent)
                assert (
                    np.max(np.abs(my_scores)) <= self.tol_one
                ), "error for the first do nothing"

                scores2 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=10)
                assert scores2._recomputed_dn
                assert scores2._recomputed_no_ov_rp

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

    def test_modif_nb_scenario(self):
        """
        test that i can modify the nb_scenario and it properly recomputes it when it increased and not
        when it decreases
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5)

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                my_agent = DoNothingAgent(env.action_space)
                my_scores, *_ = scores.get(my_agent)
                assert (
                    np.max(np.abs(my_scores)) <= self.tol_one
                ), "error for the first do nothing"

                scores2 = ScoreL2RPN2020(env, nb_scenario=4, verbose=0, max_step=5)
                assert scores2._recomputed_dn
                assert scores2._recomputed_no_ov_rp

                scores2 = ScoreL2RPN2020(env, nb_scenario=3, verbose=0, max_step=5)
                assert not scores2._recomputed_dn
                assert not scores2._recomputed_no_ov_rp

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

    def test_modif_scores_func(self):
        """
        test that the statistics are recomputed when the score function changes: the reference runs
        computed with one score function must not be used to score with another one
        """
        class DoubleLossScore(L2RPNSandBoxScore):
            def __init__(self, logger=None):
                super().__init__(alpha_loss=2.0, logger=logger)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5)
                try:
                    assert scores._recomputed_dn
                    assert scores._recomputed_no_ov_rp

                    scores2 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5,
                                             scores_func=DoubleLossScore)
                    assert scores2._recomputed_dn
                    assert scores2._recomputed_no_ov_rp
                    my_scores, *_ = scores2.get(DoNothingAgent(env.action_space))
                    assert (
                        np.max(np.abs(my_scores)) <= self.tol_one
                    ), "do nothing should score 0 with the new score function"

                    # same score function: the statistics are reused
                    scores3 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5,
                                             scores_func=DoubleLossScore)
                    assert not scores3._recomputed_dn
                    assert not scores3._recomputed_no_ov_rp
                finally:
                    scores.clear_all()

    def test_modif_seeds(self):
        """
        test that the statistics are recomputed when the seeds change, and reused when they are
        the same (or when fewer scenarios are asked with the same first seeds)
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5,
                                        env_seeds=[0, 1], agent_seeds=[2, 3])
                try:
                    assert scores._recomputed_dn
                    assert scores._recomputed_no_ov_rp

                    # same seeds: the statistics are reused
                    scores2 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5,
                                             env_seeds=[0, 1], agent_seeds=[2, 3])
                    assert not scores2._recomputed_dn
                    assert not scores2._recomputed_no_ov_rp

                    # fewer scenarios with the same first seeds: the statistics are reused
                    scores3 = ScoreL2RPN2020(env, nb_scenario=1, verbose=0, max_step=5,
                                             env_seeds=[0], agent_seeds=[2])
                    assert not scores3._recomputed_dn
                    assert not scores3._recomputed_no_ov_rp

                    # other environment seeds: the statistics are recomputed
                    scores4 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5,
                                             env_seeds=[4, 5], agent_seeds=[2, 3])
                    assert scores4._recomputed_dn
                    assert scores4._recomputed_no_ov_rp

                    # other agent seeds: the statistics are recomputed
                    scores5 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5,
                                             env_seeds=[4, 5], agent_seeds=[6, 7])
                    assert scores5._recomputed_dn
                    assert scores5._recomputed_no_ov_rp
                finally:
                    scores.clear_all()

    def test_modif_parameters(self):
        """
        test that the statistics are recomputed when the parameters of the environment change, and
        reused when they are the same
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5)
                param = copy.deepcopy(env.parameters)
            try:
                assert scores._recomputed_dn
                assert scores._recomputed_no_ov_rp

                param.NB_TIMESTEP_OVERFLOW_ALLOWED += 1
                with grid2op.make("rte_case5_example", test=True, param=param,
                                  _add_to_name=type(self).__name__) as env:
                    scores2 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5)
                    assert scores2._recomputed_dn
                    assert scores2._recomputed_no_ov_rp

                    # same parameters: the statistics are reused
                    scores3 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=5)
                    assert not scores3._recomputed_dn
                    assert not scores3._recomputed_no_ov_rp
            finally:
                scores.clear_all()

    def test_reco_noov_80(self):
        """test that do nothing has a score of 80.0 if it is run with "no overflow disconnection" """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make("rte_case5_example", test=True, _add_to_name=type(self).__name__) as env:
                # I cannot decrease the max step: it must be above the number of steps the do nothing does
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=130)
                assert scores._recomputed_dn
                assert scores._recomputed_no_ov_rp

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                my_agent = DoNothingAgent(env.action_space)
                my_scores, *_ = scores.get(my_agent)
                assert (
                    np.max(np.abs(my_scores)) <= self.tol_one
                ), "error for the first do nothing"

            param = Parameters()
            param.NO_OVERFLOW_DISCONNECTION = True
            with grid2op.make("rte_case5_example", test=True, param=param, _add_to_name=type(self).__name__) as env:
                scores2 = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=130)
                assert not scores2._recomputed_dn
                assert not scores2._recomputed_no_ov_rp
                my_agent = RecoPowerlineAgent(env.action_space)
                my_scores, *_ = scores2.get(my_agent)
                assert np.max(np.abs(np.array(my_scores) - 80.0)) <= self.tol_one

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )


class TestICAPSSCORE(HelperTests, unittest.TestCase):
    """test teh grid2op.utils.EpisodeStatistics"""

    def test_can_compute(self):
        """test that i can initialize the score and then delete the statistics"""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make(
                os.path.join(PATH_DATA_TEST, "l2rpn_neurips_2020_track1_with_alarm"),
                test=True,
                _add_to_name=type(self).__name__
            ) as env:
                scores = ScoreICAPS2021(
                    env,
                    nb_scenario=2,
                    verbose=0,
                    max_step=50,
                    env_seeds=[1, 2],  # with these seeds do nothing goes till the end
                    agent_seeds=[3, 4],
                )
                my_agent = DoNothingAgent(env.action_space)
                scores_this, n_played, total_ts = scores.get(my_agent)
                for (ep_score, op_score, alarm_score) in scores_this:
                    assert (
                        np.abs(ep_score - 30.0) <= self.tol_one
                    ), f"wrong score for the episode: {ep_score} vs 30."
                    assert np.abs(op_score - 0.0) <= self.tol_one, (
                        f"wrong score for the operationnal cost: " f"{op_score} vs 0."
                    )
                    assert np.abs(alarm_score - 100.0) <= self.tol_one, (
                        f"wrong score for the alarm: " f"{alarm_score} vs 100."
                    )

                # the statistics have been properly computed
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreICAPS2021.NAME_DN),
                    )
                )
                assert os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreICAPS2021.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )

                # delete them
                scores.clear_all()
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN),
                    )
                )
                # assert not os.path.exists(os.path.join(env.get_path_env(),
                #                                        EpisodeStatistics.get_name_dir(ScoreL2RPN2020.NAME_DN_NO_OVERWLOW)))
                assert not os.path.exists(
                    os.path.join(
                        env.get_path_env(),
                        EpisodeStatistics.get_name_dir(
                            ScoreL2RPN2020.NAME_RP_NO_OVERFLOW
                        ),
                    )
                )


class TestScoreL2RPN2020SecurityDefenses(HelperTests, unittest.TestCase):
    """Test the two path-injection defenses in ScoreL2RPN2020.get (S2083)."""

    def test_hash_tamper_raises(self):
        """Layer 1: modifying metadata.json without updating the hash is detected."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make(
                "rte_case5_example", test=True, _add_to_name=type(self).__name__
            ) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=10)
                metadata_path = os.path.join(
                    scores.stat_dn.path_save_stats, EpisodeStatistics.METADATA
                )
                # read, inject a path traversal, write back — without touching the hash
                with open(metadata_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                raw["0"]["scenario_name"] = "../../etc/passwd"
                with open(metadata_path, "w", encoding="utf-8") as f:
                    json.dump(raw, f)

                with self.assertRaises(RuntimeError):
                    scores.stat_dn.get_metadata()

                scores.clear_all()

    def test_mac_cannot_be_reforged(self):
        """Layer 1 (stronger): updating the hash field with a plain blake2b of the
        tampered content is still detected because the stored MAC requires the
        secret key derived from the environment grid files."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make(
                "rte_case5_example", test=True, _add_to_name=type(self).__name__
            ) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=10)
                metadata_path = os.path.join(
                    scores.stat_dn.path_save_stats, EpisodeStatistics.METADATA
                )
                with open(metadata_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)

                # inject a path traversal
                raw["0"]["scenario_name"] = "../../etc/passwd"
                # also refresh the hash field using a plain blake2b (no key) —
                # this is what an attacker would do to fool the old scheme
                hash_key = scores.stat_dn._get_hash_key_from_path(
                    scores.stat_dn.path_save_stats
                )
                raw_without_hash = {k: v for k, v in raw.items() if k != hash_key}
                forged_hash = blake2b(
                    json.dumps(raw_without_hash, sort_keys=True, indent=4).encode("utf-8")
                ).hexdigest()
                raw[hash_key] = forged_hash
                with open(metadata_path, "w", encoding="utf-8") as f:
                    json.dump(raw, f)

                # the keyed MAC check must still catch the tampered file
                with self.assertRaises(RuntimeError):
                    scores.stat_dn.get_metadata()

                scores.clear_all()

    def test_regex_rejects_path_traversal(self):
        """Layer 2: scenario names containing '/' are rejected by the regex allowlist."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make(
                "rte_case5_example", test=True, _add_to_name=type(self).__name__
            ) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=10)
                my_agent = DoNothingAgent(env.action_space)

                # build a metadata dict that bypasses the hash check but carries a
                # malicious scenario name — this is what an attacker could achieve if the
                # hash were absent or compromised
                malicious_meta = copy.deepcopy(scores.stat_dn.get_metadata())
                malicious_meta["0"]["scenario_name"] = "../../etc/passwd"

                with patch.object(
                    scores.stat_dn, "get_metadata", return_value=malicious_meta
                ):
                    with self.assertRaises(RuntimeError):
                        scores.get(my_agent)

                scores.clear_all()

    def test_dotdot_passes_regex_but_containment_check_blocks_it(self):
        """Layer 3 (realpath containment check, fix for S2083).

        A bare '..' has no '/' so it passes REGEX_SPLIT, which only blocks
        multi-component paths like '../../etc/passwd'.  Before the fix,
        os.path.join(path_save, '..', META_FILE) would silently read a file
        one directory above path_save.  The realpath containment check now
        catches this case.
        """
        # First, confirm that '..' passes the regex — documenting WHY the regex
        # alone is not sufficient.
        self.assertIsNotNone(
            re.match(EpisodeStatistics.REGEX_SPLIT_COMPILED, ".."),
            "'..' contains only dots which are in the allowed charset — "
            "regex alone cannot block single-component traversal",
        )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with grid2op.make(
                "rte_case5_example", test=True, _add_to_name=type(self).__name__
            ) as env:
                scores = ScoreL2RPN2020(env, nb_scenario=2, verbose=0, max_step=10)
                my_agent = DoNothingAgent(env.action_space)

                malicious_meta = copy.deepcopy(scores.stat_dn.get_metadata())
                malicious_meta["0"]["scenario_name"] = ".."

                with patch.object(
                    scores.stat_dn, "get_metadata", return_value=malicious_meta
                ):
                    with self.assertRaises(RuntimeError):
                        scores.get(my_agent)

                scores.clear_all()


if __name__ == "__main__":
    unittest.main()
