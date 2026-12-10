# Copyright (c) 2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import os
import unittest
import warnings

import grid2op
from grid2op.Chronics import Multifolder, MultifolderWithCache


class _SampleNextChronicsFilterBase:
    """`sample_next_chronics` after `set_filter` must play the chronics it samples.

    "02" and "04" have ids 2 and 4 among the 20 chronics of rte_case5_example: both ids are even, so
    using the sampled id instead of its position in the filtered order always played "02".
    """

    chronics_class = None
    kept = ("02", "04")

    def setUp(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.env = grid2op.make("rte_case5_example", test=True, chronics_class=self.chronics_class,
                                    _add_to_name=type(self).__name__)
        self.env.chronics_handler.real_data.set_filter(lambda path: os.path.basename(path) in self.kept)
        self.env.chronics_handler.reset()
        self.env.seed(0)

    def tearDown(self) -> None:
        self.env.close()

    def _played(self) -> str:
        return os.path.basename(self.env.chronics_handler.get_name())

    def test_sampled_chronic_is_played(self):
        for probabilities, expected in (([0.0, 1.0], "04"), ([1.0, 0.0], "02"), ([0.0, 1.0], "04")):
            self.env.chronics_handler.sample_next_chronics(probabilities)
            self.env.reset()
            assert self._played() == expected, f"sampled {expected}, played {self._played()}"

    def test_uniform_sampling_reaches_every_kept_chronic(self):
        played = set()
        for _ in range(20):
            self.env.chronics_handler.sample_next_chronics()
            self.env.reset()
            played.add(self._played())
        assert played == set(self.kept), f"played only {sorted(played)}"


class TestSampleNextChronicsFilterMultifolder(_SampleNextChronicsFilterBase, unittest.TestCase):
    chronics_class = Multifolder


class TestSampleNextChronicsFilterMultifolderWithCache(_SampleNextChronicsFilterBase, unittest.TestCase):
    chronics_class = MultifolderWithCache


if __name__ == "__main__":
    unittest.main()
