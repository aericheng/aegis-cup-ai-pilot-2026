"""S3-pinned control-surface sign conventions (docs/bfm-v0-spec.md §1a/§1b).

Measured against the real JSBSim F-16 model (``arena.sim.DualSim``, side
A), 1 s open-loop steps from trim, seed 0 (see
``tests/test_bfm_v0.py::test_s3_*`` which re-measures and asserts against
these constants directly -- per the task's explicit instruction, elevator
and aileron sign are never assumed from memory, only from this
measurement). Raw probe output (``velocities/p-rad_sec``,
``attitude/theta-deg``, ``accelerations/n-pilot-z-norm``, all read after
1 s / 60 ticks of holding the command constant, ``dt=1/60``):

    aileron = +0.5  -> p-rad_sec ends at +1.18 (rolls right)
    aileron = -0.5  -> p-rad_sec ends at -1.24 (rolls left)
    elevator = -0.5 -> theta +8.33 deg (nose up),  n-pilot-z-norm -1.67 (pull)
    elevator = +0.5 -> theta -11.32 deg (nose down), n-pilot-z-norm +1.05 (push)

(baseline, zero input: theta -1.66 deg, n-pilot-z-norm -0.37 after 1 s from
level trim at 340 kt -- the aircraft is not perfectly trimmed at t=0, so the
baseline drifts too; direction is read relative to that baseline.)
"""
from __future__ import annotations

AILERON_ROLL_SIGN = 1.0
"""+aileron -> +``velocities/p-rad_sec`` (rolls right)."""

RUDDER_YAW_SIGN = -1.0
"""+rudder -> -``velocities/r-rad_sec`` (nose yaws LEFT). Measured
2026-09-25, same method (DualSim side A, level trim ~340 kt, seeds 0/1/2,
aileron/elevator 0, throttle 0.5), deltas vs. the zero-input baseline:

    rudder +0.5, 1 s -> r -0.005 rad/s, psi -0.32 deg, beta +0.30 deg, phi +0.01 deg
    rudder -0.5, 1 s -> r +0.005 rad/s, psi +0.32 deg, beta -0.30 deg, phi -0.01 deg
    rudder +1.0, 1 s -> psi -0.51 deg, beta +0.47 deg
    rudder +0.5, 3 s -> psi -0.62 deg, beta +0.42 deg, phi -1.06 deg (rolls left)
    rudder +1.0, 3 s -> psi -0.96 deg, beta +0.65 deg, phi -1.67 deg

Effect is small and the yaw rate washes out (r at 3 s is ~1/3 of 1 s):
full rudder buys < 1 deg of heading over 3 s at this flight condition.
Only this one flight condition was probed."""

ELEVATOR_PULL_SIGN = -1.0
"""Sign of the elevator command that pulls (nose up, more negative *raw*
``accelerations/n-pilot-z-norm`` -- the real JSBSim property measured
above). This is a fact about the physical FDM, not about the ICD ``obs``
array agents actually receive.

The g-acc field agents see (``obs[14]``, ``arena/sim.py`` ``icd_obs``)
uses the *opposite* sign of that raw property, the canonical pull-positive
convention: level flight ~= +1.0 and a real 9G pull as high as +9.33 -- a
pull *increases* ``obs[14]``. That is what the pre-10/08 host sent (host
CSV, docs/host-scoring-reverse.md E). The host of the 10/08 package sends
the raw property instead; ``player/player_bfm.py`` negates it at the
boundary (``arena/host_obs.py``) and ``arena/sim.py`` negates the raw
JSBSim value before it reaches ``obs[14]``, so agents see the canonical
convention on both paths.

So "does this elevator command push obs[14] further from zero" is **not**
``elevator * obs[14] > 0`` -- that was the pre-fix bug (docs/host-scoring-
reverse.md E/F#5): it silently assumed obs[14] shared the raw property's
sign, so it never triggered for real on the host (elevator and obs[14]
have *opposite* sign while pulling), and the competition's 9G soft limit
never actually engaged. The correct same-sign test needs one extra step:
``pull_cmd = elevator * ELEVATOR_PULL_SIGN`` (>0 means this command is a
pull), then ``would_increase = pull_cmd * obs[14] > 0`` (obs[14] already
in the canonical convention: positive while pulling)."""
