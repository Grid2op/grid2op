..  SPDX-License-Identifier: MPL-2.0
..  This file is part of Grid2Op, Grid2Op a testbed platform to model sequential decision making in power systems.

.. currentmodule:: grid2op.VoltageControler

.. _voltage-controler-module:


Voltage Controler
===================================

This page is organized as follow:

.. contents:: Table of Contents
    :depth: 3

Objectives
-----------
Powergrid are really complex objects. One of this complexity comes from the management of the voltages.

To make the difference between ensuring the safety (in terms of thermal limit and powerflow) and the voltages
magement, we decided to split these two concepts on different class.

Typically, the safety (make sure every powerline is bellow its thermal limit) is ensured by an :class:`grid2op.Agent`
and the voltage control is performed by a :class:`grid2op.VoltageControler`.

This module presents the class that can be modified to adapt (on the fly) the setpoint of the generators with
respect to the voltage magnitude.

Voltage magnitude plays a big part in real time operation process. Bad voltages can lead to different kind of problem
varying from:

- high losses (the higher the voltages, the lower the losses in general)
- equipment failures (typically if the voltages are too high)
- a really bad "quality of electricity" for consumers (if voltages is too low)
- partial or total blackout in case of voltage collapse (mainly if voltages are too low)

We wanted, in this package, to treat the voltages setpoint of the generators differently from the other
part of the game. This module exposes the main class to do this.

.. _voltage-constraints:

Voltage constraints
--------------------
The voltage magnitudes are computed by the backend and are part of the observation (expressed in kV, see for example
:attr:`grid2op.Observation.BaseObservation.v_or`, :attr:`grid2op.Observation.BaseObservation.v_ex`,
:attr:`grid2op.Observation.BaseObservation.load_v` or :attr:`grid2op.Observation.BaseObservation.gen_v`) but,
as of writing, **grid2op does not check them**.

Any action can modify the voltages, including the topological actions (which can change the voltages a lot at
some buses), and nothing in the environment prevents it:

- the description of the grid, in grid2op, does not contain any limit on the voltages
- no action is "illegal" because of its effect on the voltages
- the episode does not end because a voltage is "too high" or "too low" (unless the backend cannot find a solution
  to the powerflow equations, which ends the episode whatever the reason)

There are multiple reasons for this, among which:

- grid2op focuses on the management of the flows on the powerlines, and the available environments have mainly been
  calibrated based on these flows, not on the voltages
- depending on the backend, the voltages can be modeled with less fidelity than the flows. For example the default
  backend (:class:`grid2op.Backend.PandaPowerBackend`) does not take into account the maximum reactive power
  the generators can produce or absorb.

If the voltages matter for your usecase, you can take them into account yourself, for example with:

- a reward (see :ref:`reward-module`) that depends on the voltages, as in the example below
- a backend for which the powerflow "diverges" when the voltages are outside of some bounds (its
  :func:`grid2op.Backend.Backend.runpf` method returns ``False``, see :ref:`create-backend-module`): in this case
  the episode is over

In both cases, you need to provide the bounds yourself.

.. code-block:: python

    import grid2op
    from grid2op.Reward import BaseReward


    class VoltageInBoundsReward(BaseReward):
        """1. if the voltages at both sides of all the connected powerlines are within the bounds, 0. otherwise"""
        def __init__(self, v_or_min, v_or_max, v_ex_min, v_ex_max, logger=None):
            super().__init__(logger)
            self.reward_min = 0.
            self.reward_max = 1.
            # the bounds, in kV, for each side of each powerline
            self.v_or_min = v_or_min
            self.v_or_max = v_or_max
            self.v_ex_min = v_ex_min
            self.v_ex_max = v_ex_max

        def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
            if has_error:
                return self.reward_min
            obs = env.get_obs()
            in_bounds = ((obs.v_or >= self.v_or_min) & (obs.v_or <= self.v_or_max) &
                         (obs.v_ex >= self.v_ex_min) & (obs.v_ex <= self.v_ex_max))
            # the voltages of the disconnected powerlines are 0.: they are ignored
            return self.reward_max if in_bounds[obs.line_status].all() else self.reward_min


    env_name = "l2rpn_case14_sandbox"

    # for the example, the bounds are at +/- 5% of the voltages of the first observation
    obs = grid2op.make(env_name).reset()
    voltage_reward = VoltageInBoundsReward(v_or_min=0.95 * obs.v_or, v_or_max=1.05 * obs.v_or,
                                           v_ex_min=0.95 * obs.v_ex, v_ex_max=1.05 * obs.v_ex)

    env = grid2op.make(env_name, reward_class=voltage_reward)
    obs = env.reset()
    obs, reward, done, info = env.step(env.action_space())
    # reward is 1. if all the voltages are within the bounds, 0. otherwise

Detailed Documentation by class
--------------------------------
.. automodule:: grid2op.VoltageControler
    :members:
    :autosummary:

.. include:: final.rst
