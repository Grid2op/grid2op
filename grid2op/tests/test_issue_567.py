# Copyright (c) 2027, RTE (https://www.rte-france.com)
# See AUTHORS.txt
# This Source Code Form is subject to the terms of the Mozilla Public License, version 2.0.
# If a copy of the Mozilla Public License, version 2.0 was not distributed with this file,
# you can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
# This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

import subprocess
import sys
import unittest


SLOW_MODULES = ("pandapower", "numba", "scipy.optimize")


class Issue567Tester(unittest.TestCase):
    """some modules are slow to import: "import grid2op" should not import them"""

    def _slow_modules_imported(self, code):
        # a new python process is needed: the modules are already imported in the one running the tests
        code = (f"import sys; {code}; "
                f"print(' '.join(el for el in {SLOW_MODULES} if el in sys.modules))")
        res = subprocess.run([sys.executable, "-W", "ignore", "-c", code],
                             capture_output=True,
                             text=True)
        assert res.returncode == 0, res.stderr
        return res.stdout.split()

    def test_import_grid2op(self):
        assert self._slow_modules_imported("import grid2op") == []

    def test_import_backend_class(self):
        assert self._slow_modules_imported("from grid2op.Backend import PandaPowerBackend") == []

    def test_pandapower_imported_when_used(self):
        imported = self._slow_modules_imported("import grid2op; "
                                               "env = grid2op.make('l2rpn_case14_sandbox', test=True); "
                                               "env.close()")
        assert "pandapower" in imported


if __name__ == "__main__":
    unittest.main()
