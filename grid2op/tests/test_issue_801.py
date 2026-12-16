# Copyright (c) 2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import unittest
import warnings

import grid2op
import numpy as np

from grid2op.dtypes import dt_float
from grid2op.Exceptions import AmbiguousAction


class TestIssue801(unittest.TestCase):
    def setUp(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.env = grid2op.make(
                "rte_case5_example",
                test=True,
                _add_to_name=type(self).__name__,
            )

    def tearDown(self):
        self.env.close()

    def test_bus_setter_rejects_fractional_values_without_mutating_the_action(self):
        act = self.env.action_space()
        original = act.load_set_bus.copy()

        with self.assertRaises(AmbiguousAction):
            act.load_set_bus = [(0, 1.5)]

        self.assertEqual(act.load_set_bus.tolist(), original.tolist())

    def test_line_status_setter_rejects_fractional_values(self):
        act = self.env.action_space()

        with self.assertRaises(AmbiguousAction):
            act.set_line_status = [(0, -1.5)]

    def test_vector_setter_rejects_fractional_values_across_numpy_dtypes(self):
        for dtype in (np.float16, np.float32, np.float64, np.longdouble, object):
            with self.subTest(dtype=dtype):
                act = self.env.action_space()
                original = act.load_set_bus.copy()
                values = np.zeros(self.env.n_load, dtype=dtype)
                values[0] = 1.5

                with self.assertRaises(AmbiguousAction):
                    act.load_set_bus = values

                self.assertEqual(act.load_set_bus.tolist(), original.tolist())

                whole_values = np.zeros(self.env.n_load, dtype=dtype)
                whole_values[0] = 1.0
                # The vector API already rejects these floating dtypes,
                # including longdouble on platforms where it aliases float64.
                if whole_values.dtype in (np.dtype(dt_float), np.dtype(np.float64)):
                    with self.assertRaises(AmbiguousAction):
                        act.load_set_bus = whole_values
                else:
                    act.load_set_bus = whole_values
                    self.assertEqual(act.load_set_bus[0], 1)

    def test_whole_valued_float_values_are_still_accepted(self):
        act = self.env.action_space()

        act.load_set_bus = [(0, 2.0)]
        act.set_line_status = [(0, -1.0)]

        self.assertEqual(act.load_set_bus[0], 2)
        self.assertEqual(act.set_line_status[0], -1)

    def test_bus_setter_still_accepts_numeric_bytes(self):
        act = self.env.action_space()

        act.load_set_bus = [(0, b"2")]

        self.assertEqual(act.load_set_bus[0], 2)


if __name__ == "__main__":
    unittest.main()
