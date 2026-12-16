# Copyright (c) 2026, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import os
import shutil
import tempfile
import unittest
import warnings
from unittest import mock

from packaging import version

import grid2op
from grid2op.Backend import PandaPowerBackend
from grid2op.Backend.backend import _hint_storage_not_loaded
from grid2op.tests.helper_path_test import PATH_DATA

STORAGE_CSV = "storage_units_charac.csv"
STORAGE_CSV_HEADER = "Emax,Emin,name,type,max_p_prod,max_p_absorb,marginal_cost\n"
STORAGE_CSV_CONTENT = (STORAGE_CSV_HEADER +
                       "15,0,storage_5_0,battery,5,5,20\n"
                       "7,0,storage_3_1,battery,10,10,20\n")
# a class defined in lightsim2grid, without the need to install it
FakeLightSimBackend = type("FakeLightSimBackend", (), {"__module__": "lightsim2grid.lightSimBackend"})


class TestStorageDataIgnored(unittest.TestCase):
    """the environment describes storage units the backend did not find on the grid: they are dropped,
    which must not be silent"""
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp()
        self.env_path = os.path.join(self.tmp_dir, "rte_case5_example")
        shutil.copytree(os.path.join(PATH_DATA, "rte_case5_example"), self.env_path,
                        ignore=shutil.ignore_patterns("__pycache__", "_statistics", "_grid2op_classes"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir)

    def _write_storage_csv(self, content):
        with open(os.path.join(self.env_path, STORAGE_CSV), "w", encoding="utf-8") as f:
            f.write(content)

    def _make_env(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            env = grid2op.make(self.env_path, test=True, _add_to_name=type(self).__name__)
        n_storage = type(env).n_storage
        env.close()
        return n_storage, [str(el.message) for el in w if STORAGE_CSV in str(el.message)]

    def test_warns_when_storage_dropped(self):
        self._write_storage_csv(STORAGE_CSV_CONTENT)
        n_storage, msgs = self._make_env()
        assert n_storage == 0
        assert len(msgs) == 1, msgs
        assert "describes 2 storage unit(s)" in msgs[0]
        assert "PandaPowerBackend" in msgs[0]
        assert "lightsim2grid" not in msgs[0]

    def test_no_warning_without_storage_csv(self):
        n_storage, msgs = self._make_env()
        assert n_storage == 0
        assert not msgs, msgs

    def test_no_warning_empty_storage_csv(self):
        self._write_storage_csv(STORAGE_CSV_HEADER)
        n_storage, msgs = self._make_env()
        assert n_storage == 0
        assert not msgs, msgs


class TestHintStorageNotLoaded(unittest.TestCase):
    """the hint pointing at lightsim2grid older than the version reading the storage table of a MATPOWER file"""
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir)

    def _add_grid_file(self, name):
        with open(os.path.join(self.tmp_dir, name), "w", encoding="utf-8"):
            pass

    def _hint(self, ls_version, backend_cls=FakeLightSimBackend):
        ls_version = version.parse(ls_version) if ls_version is not None else None
        with mock.patch("grid2op.Backend.backend._lightsim2grid_version", return_value=ls_version):
            return _hint_storage_not_loaded(backend_cls, self.tmp_dir)

    def test_old_lightsim2grid_matpower(self):
        for grid_file in ["grid.mat", "grid.m"]:
            with self.subTest(grid_file=grid_file):
                self._add_grid_file(grid_file)
                hint = self._hint("1.3.2")
                assert "lightsim2grid 1.3.2" in hint
                assert "1.3.3" in hint
                os.remove(os.path.join(self.tmp_dir, grid_file))

    def test_recent_lightsim2grid(self):
        self._add_grid_file("grid.mat")
        for ls_version in ["1.3.3.dev0", "1.3.3", "1.4.0"]:
            with self.subTest(ls_version=ls_version):
                assert self._hint(ls_version) == ""

    def test_lightsim2grid_not_installed(self):
        self._add_grid_file("grid.mat")
        assert self._hint(None) == ""

    def test_not_matpower(self):
        self._add_grid_file("grid.json")
        assert self._hint("1.3.2") == ""

    def test_not_lightsim2grid(self):
        self._add_grid_file("grid.mat")
        assert self._hint("1.3.2", backend_cls=PandaPowerBackend) == ""


if __name__ == "__main__":
    unittest.main()
