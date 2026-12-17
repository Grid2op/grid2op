# Copyright (c) 2019-2020, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import unittest
import warnings
import numpy as np

from grid2op.tests.helper_path_test import PATH_DATA_TEST_PP, PATH_DATA_TEST

import grid2op
from grid2op.Backend import PandaPowerBackend
from grid2op.Chronics import ChangeNothing
from grid2op.tests.BaseRedispTest import (
    BaseTestRedispatch,
    BaseTestRedispatchChangeNothingEnvironment,
)
from grid2op.tests.BaseRedispTest import (
    BaseTestRedispTooLowHigh,
    BaseTestDispatchRampingIllegalETC,
)
from grid2op.tests.BaseRedispTest import BaseTestLoadingAcceptAlmostZeroSumRedisp

PATH_DATA_TEST_INIT = PATH_DATA_TEST
PATH_DATA_TEST = PATH_DATA_TEST_PP


class TestRedispatch(BaseTestRedispatch, unittest.TestCase):
    def setUp(self):
        # TODO find something more elegant
        BaseTestRedispatch.setUp(self)

    def tearDown(self):
        # TODO find something more elegant
        BaseTestRedispatch.tearDown(self)

    def make_backend(self, detailed_infos_for_cascading_failures=False):
        return PandaPowerBackend(
            detailed_infos_for_cascading_failures=detailed_infos_for_cascading_failures
        )


class TestRedispatchChangeNothingEnvironment(
    BaseTestRedispatchChangeNothingEnvironment, unittest.TestCase
):
    def setUp(self):
        # TODO find something more elegant
        BaseTestRedispatchChangeNothingEnvironment.setUp(self)

    def tearDown(self):
        # TODO find something more elegant
        BaseTestRedispatchChangeNothingEnvironment.tearDown(self)

    def make_backend(self, detailed_infos_for_cascading_failures=False):
        return PandaPowerBackend(
            detailed_infos_for_cascading_failures=detailed_infos_for_cascading_failures
        )


class TestRedispTooLowHigh(BaseTestRedispTooLowHigh, unittest.TestCase):
    def setUp(self):
        # TODO find something more elegant
        BaseTestRedispTooLowHigh.setUp(self)

    def tearDown(self):
        # TODO find something more elegant
        BaseTestRedispTooLowHigh.tearDown(self)

    def make_backend(self, detailed_infos_for_cascading_failures=False):
        return PandaPowerBackend(
            detailed_infos_for_cascading_failures=detailed_infos_for_cascading_failures
        )


class TestDispatchRampingIllegalETC(BaseTestDispatchRampingIllegalETC, unittest.TestCase):
    def setUp(self):
        # TODO find something more elegant
        BaseTestDispatchRampingIllegalETC.setUp(self)

    def tearDown(self):
        # TODO find something more elegant
        BaseTestDispatchRampingIllegalETC.tearDown(self)

    def make_backend(self, detailed_infos_for_cascading_failures=False):
        return PandaPowerBackend(
            detailed_infos_for_cascading_failures=detailed_infos_for_cascading_failures
        )


class TestLoadingAcceptAlmostZeroSumRedisp(
    BaseTestLoadingAcceptAlmostZeroSumRedisp, unittest.TestCase
):
    def setUp(self):
        # TODO find something more elegant
        BaseTestLoadingAcceptAlmostZeroSumRedisp.setUp(self)

    def tearDown(self):
        # TODO find something more elegant
        BaseTestLoadingAcceptAlmostZeroSumRedisp.tearDown(self)

    def make_backend(self, detailed_infos_for_cascading_failures=False):
        return PandaPowerBackend(
            detailed_infos_for_cascading_failures=detailed_infos_for_cascading_failures
        )


class TestRedispatchChangeNothingIssue815(unittest.TestCase):
    """Regression tests for Grid2Op/grid2op#815 with chronics_class=ChangeNothing."""

    def setUp(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.env = grid2op.make(
                "rte_case14_realistic",
                test=True,
                backend=PandaPowerBackend(),
                chronics_class=ChangeNothing,
                _add_to_name=type(self).__name__,
            )

    def tearDown(self):
        self.env.close()

    def test_redispatch_after_do_nothing_no_uninit_memory(self):
        """Redispatching after do_nothing must initialize prod_p from base setpoint, not uninitialized memory."""
        obs, reward, done, info = self.env.step(self.env.action_space())
        self.assertFalse(done)
        base_gen0 = float(obs.gen_p[0])

        act = self.env.action_space({"redispatch": [(0, +1.0), (4, -1.0)]})
        obs, reward, done, info = self.env.step(act)
        self.assertFalse(done)
        self.assertFalse(info["failed_redispatching"])
        self.assertEqual(info["exception"], [])
        self.assertTrue(np.isfinite(obs.gen_p[0]))
        self.assertAlmostEqual(float(obs.gen_p[0]), base_gen0 + 1.0, places=3)

    def test_redispatch_immediately_after_reset(self):
        """reset() must initialize _gen_activeprod_t_redisp so step 1 redispatching succeeds."""
        obs = self.env.reset()
        self.assertTrue(
            np.allclose(self.env._gen_activeprod_t_redisp, self.env._gen_activeprod_t)
        )
        base_gen0 = float(obs.gen_p[0])

        act = self.env.action_space({"redispatch": [(0, +1.0), (4, -1.0)]})
        obs, reward, done, info = self.env.step(act)
        self.assertFalse(done)
        self.assertFalse(info["failed_redispatching"])
        self.assertEqual(info["exception"], [])
        self.assertAlmostEqual(float(obs.gen_p[0]), base_gen0 + 1.0, places=3)

        # Also verify a second reset() after redispatching clears stale state
        obs = self.env.reset()
        self.assertTrue(
            np.allclose(self.env._gen_activeprod_t_redisp, self.env._gen_activeprod_t)
        )
        base_gen0_reset2 = float(obs.gen_p[0])
        obs, reward, done, info = self.env.step(act)
        self.assertFalse(done)
        self.assertFalse(info["failed_redispatching"])
        self.assertEqual(info["exception"], [])
        self.assertAlmostEqual(float(obs.gen_p[0]), base_gen0_reset2 + 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
