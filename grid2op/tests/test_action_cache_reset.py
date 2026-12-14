# Copyright (c) 2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import unittest
import warnings

import numpy as np

import grid2op
from grid2op.Action import CompleteAction


class TestActionCacheReset(unittest.TestCase):
    """Modifying an action in place (property setters, ``+=``, ...) must invalidate
    the cached vector returned by ``to_vect()`` and the cached topological impact."""

    def setUp(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.env = grid2op.make("educ_case14_storage",
                                    test=True,
                                    action_class=CompleteAction,
                                    _add_to_name=type(self).__name__)
        return super().setUp()

    def tearDown(self) -> None:
        self.env.close()
        return super().tearDown()

    def _check_vect_after_setter(self, attr_nm, value, dict_):
        act = self.env.action_space()
        act.to_vect()  # fill the cache
        setattr(act, attr_nm, value)
        expected = self.env.action_space(dict_).to_vect()
        assert np.array_equal(act.to_vect(), expected, equal_nan=True), f"stale to_vect() after setting {attr_nm}"

    def test_to_vect_after_setters(self):
        n_sub1 = type(self.env.action_space).sub_info[1]
        cases = [
            ("set_bus", [(0, 2)], {"set_bus": [(0, 2)]}),
            ("load_set_bus", [(0, 2)], {"set_bus": {"loads_id": [(0, 2)]}}),
            ("gen_set_bus", [(0, 2)], {"set_bus": {"generators_id": [(0, 2)]}}),
            ("storage_set_bus", [(0, 2)], {"set_bus": {"storages_id": [(0, 2)]}}),
            ("line_or_set_bus", [(0, 2)], {"set_bus": {"lines_or_id": [(0, 2)]}}),
            ("line_ex_set_bus", [(0, 2)], {"set_bus": {"lines_ex_id": [(0, 2)]}}),
            ("sub_set_bus", [(1, [2] * n_sub1)], {"set_bus": {"substations_id": [(1, [2] * n_sub1)]}}),
            ("change_bus", [0], {"change_bus": [0]}),
            ("load_change_bus", [0], {"change_bus": {"loads_id": [0]}}),
            ("gen_change_bus", [0], {"change_bus": {"generators_id": [0]}}),
            ("storage_change_bus", [0], {"change_bus": {"storages_id": [0]}}),
            ("line_or_change_bus", [0], {"change_bus": {"lines_or_id": [0]}}),
            ("line_ex_change_bus", [0], {"change_bus": {"lines_ex_id": [0]}}),
            ("sub_change_bus", [(1, [True] * n_sub1)], {"change_bus": {"substations_id": [(1, [True] * n_sub1)]}}),
            ("set_line_status", [(0, -1)], {"set_line_status": [(0, -1)]}),
            ("line_set_status", [(0, -1)], {"set_line_status": [(0, -1)]}),
            ("change_line_status", [0], {"change_line_status": [0]}),
            ("line_change_status", [0], {"change_line_status": [0]}),
            ("redispatch", [(0, 1.0)], {"redispatch": [(0, 1.0)]}),
            ("storage_p", [(0, 1.0)], {"set_storage": [(0, 1.0)]}),
            ("set_storage", [(0, 1.0)], {"set_storage": [(0, 1.0)]}),
            ("curtail", [(0, 0.5)], {"curtail": [(0, 0.5)]}),
        ]
        for attr_nm, value, dict_ in cases:
            with self.subTest(attr_nm=attr_nm):
                self._check_vect_after_setter(attr_nm, value, dict_)

    def test_to_vect_after_iadd(self):
        act = self.env.action_space()
        act.to_vect()
        act += self.env.action_space({"redispatch": [(0, 1.0)]})
        expected = self.env.action_space({"redispatch": [(0, 1.0)]}).to_vect()
        assert np.array_equal(act.to_vect(), expected, equal_nan=True)
        act += self.env.action_space({"set_line_status": [(0, -1)]})
        expected = self.env.action_space({"redispatch": [(0, 1.0)],
                                          "set_line_status": [(0, -1)]}).to_vect()
        assert np.array_equal(act.to_vect(), expected, equal_nan=True)

    def test_to_vect_after_remove_change(self):
        act = self.env.action_space({"change_bus": [0]})
        act.to_vect()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            act.remove_change()
        expected = self.env.action_space().to_vect()
        assert np.array_equal(act.to_vect(), expected, equal_nan=True)

    def test_to_vect_after_remove_line_status_from_topo(self):
        act = self.env.action_space({"set_line_status": [(0, -1)],
                                     "change_bus": {"lines_or_id": [0]}})
        act.to_vect()
        act.remove_line_status_from_topo(check_cooldown=False)
        expected = self.env.action_space({"set_line_status": [(0, -1)]}).to_vect()
        assert np.array_equal(act.to_vect(), expected, equal_nan=True)

    def test_topological_impact_after_setter(self):
        act = self.env.action_space()
        lines_impacted, subs_impacted = act.get_topological_impact(_store_in_cache=True)
        assert not subs_impacted.any()
        act.load_set_bus = [(0, 2)]
        lines_impacted, subs_impacted = act.get_topological_impact()
        sub_id = type(act).load_to_subid[0]
        assert subs_impacted[sub_id]


if __name__ == "__main__":
    unittest.main()
