"""lerobot-rollout DAgger where the leader arm follows the follower the whole time the policy runs.

Same command line as `lerobot-rollout --strategy.type=dagger` (use `just mirror ...`). Stock DAgger only
moves the leader to the follower's pose when you pause; here, while the policy is in control, every
control tick the follower's measured joint positions are written to the leader as goal positions
(leader torque on), so the leader shows exactly what the robot does and is already in place when
you take over.

Keys (stock DAgger): space = pause the policy (both arms hold), tab = start/stop your correction
(leader goes limp, you move it, the follower copies you, frames are recorded), space = give control
back to the policy (the leader starts following again), Esc = quit. Do NOT press Enter (hub upload).
"""

from __future__ import annotations

import logging
import sys
import threading

from lerobot.common.control_utils import teleop_smooth_move_to
from lerobot.rollout.strategies import dagger as dg

log = logging.getLogger("mirror")
FAR = 10.0  # if the leader is further than this (any joint) from the follower, glide over slowly first

_orig_run = dg.DAggerStrategy.run


def run_with_mirror(self, ctx):
    robot = ctx.hardware.robot_wrapper
    teleop = ctx.hardware.teleop
    events = self._events
    keys = list(teleop.feedback_features)
    lock = threading.Lock()
    state = {"torque": False, "errors": 0}

    orig_obs, orig_en, orig_dis = robot.get_observation, teleop.enable_torque, teleop.disable_torque

    def en():
        with lock:
            orig_en()
            state["torque"] = True

    def dis():
        with lock:
            orig_dis()
            state["torque"] = False

    def get_obs():
        obs = orig_obs()
        if events.phase == dg.DAggerPhase.AUTONOMOUS:
            try:
                pos = {k: float(obs[k]) for k in keys if k in obs}
                if not state["torque"]:
                    cur = teleop.get_action()
                    with lock:
                        teleop.send_feedback(cur)  # hold where it is when torque comes on (no jump)
                    far = max(abs(cur[k] - pos[k]) for k in pos)
                    teleop_smooth_move_to(teleop, pos, duration_s=1.5 if far > FAR else 0.3)
                    log.info("Leader now follows the follower")
                else:
                    with lock:
                        teleop.send_feedback(pos)
            except Exception as e:  # never let the mirror stop the robot
                state["errors"] += 1
                if state["errors"] <= 3:
                    log.warning("leader mirror write failed: %s", e)
        return obs

    teleop.enable_torque, teleop.disable_torque = en, dis
    robot.get_observation = get_obs
    try:
        return _orig_run(self, ctx)
    finally:
        robot.get_observation = orig_obs
        teleop.enable_torque, teleop.disable_torque = orig_en, orig_dis
        try:
            orig_dis()  # leave the leader limp
        except Exception:
            pass


dg.DAggerStrategy.run = run_with_mirror

if __name__ == "__main__":
    from lerobot.scripts.lerobot_rollout import main

    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
