"""lerobot-rollout with automatic miss recovery for the snowman grasp.

Same command line as `lerobot-rollout` (use `just rollout-recover ...`). It adds one thing to the base
strategy's control loop: when the gripper closes on nothing, the arm backs off and the policy tries again.

Miss signal (measured from the 100 snowman demos): when the gripper is commanded closed (~0) and holds the
snowman, its measured position stays around 9-13; closing on nothing, it drops to ~0-1.

State machine:
  free     -> the gripper has opened at least once (> OPEN_MIN) and is then commanded closed (< CMD_CLOSED)
              for SETTLE_S seconds:
                measured < EMPTY_MAX            -> MISS: recover, stay "free"
                measured >= EMPTY_MAX           -> "holding"
  holding  -> commanded open again (release in the box)  -> "released"
  released -> the next close (on the way home) is normal -> "free" (and must open again before a new check)
Never triggers near the start pose (the arm rests there with the gripper closed).

Recovery: open the gripper and move back to where the arm was BACKOFF_S seconds before it started closing
(above and before the snowman), over MOVE_S seconds; then clear the policy's queued actions and continue.
"""

from __future__ import annotations

import collections
import logging
import sys
import time

from lerobot.processor import TransitionKey
from lerobot.robots.utils import episode_ended
from lerobot.rollout.strategies import base as base_mod
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.robot_utils import precise_sleep

log = logging.getLogger("recover")

GRIP = "gripper.pos"
OPEN_MIN = 6.0  # gripper counts as opened above this
CMD_CLOSED = 5.0  # commanded gripper below this = "close"
RELEASE_CMD = 12.0  # commanded gripper above this while holding = release in the box
EMPTY_MAX = 2.2  # measured gripper below this after closing = nothing in it (tight grasps read ~3)
SETTLE_S = 0.6  # wait this long after the close command before judging
BACKOFF_S = 1.5  # go back to the pose from this long before the close started
MOVE_S = 1.2  # duration of the back-off move
OPEN_TARGET = 25.0  # gripper opening during the back-off
HOME_TOL = 12.0  # within this many units (every joint) of the start pose = at home, never a miss


def _near_home(obs: dict, home: dict | None) -> bool:
    if not home:
        return False
    return all(abs(float(obs[k]) - home[k]) < HOME_TOL for k in home if k != GRIP and k in obs)


def _move(robot, start: dict, target: dict, duration_s: float, fps: int = 50) -> None:
    steps = max(int(duration_s * fps), 1)
    for i in range(1, steps + 1):
        t = i / steps
        t = t * t * (3 - 2 * t)  # smooth start and stop
        robot.send_action({k: start[k] * (1 - t) + target[k] * t for k in target})
        precise_sleep(1 / fps)


class MissDetector:
    """Feed it every control tick; returns "miss" once when the gripper closed on nothing."""

    def __init__(self, home: dict | None):
        self.home, self.phase, self.was_open, self.close_t = home, "free", False, None

    def update(self, now: float, pose: dict, cmd: float) -> str | None:
        meas = pose[GRIP]
        if meas > OPEN_MIN:
            self.was_open = True
        closing = cmd < CMD_CLOSED
        event = None
        if self.phase == "holding":
            if cmd > RELEASE_CMD:
                self.phase, event = "released", "released"
        elif self.phase == "released":
            # the close after the release (on the way home) is normal: wait until it is really shut
            if closing and meas < EMPTY_MAX:
                self.phase, self.was_open = "free", False
            return event
        elif closing and self.was_open:
            self.close_t = self.close_t or now
            if now - self.close_t >= SETTLE_S:
                if meas >= EMPTY_MAX:
                    self.phase, event = "holding", "grasp"
                elif _near_home(pose, self.home):
                    self.was_open = False
                else:
                    event = "miss"
                    self.was_open = True  # recovery re-opens the gripper
                self.close_t = None
        if not closing:
            self.close_t = None
        return event


def run_with_recovery(self, ctx) -> None:
    engine = self._require_engine()
    cfg = ctx.runtime.cfg
    robot = ctx.hardware.robot_wrapper
    interpolator = self._require_interpolator()
    home = ctx.hardware.initial_position

    timer = CycleTimer(cfg.fps, interpolator.multiplier, records_data=False, report=ctx.runtime.cadence_report)
    history: collections.deque = collections.deque(maxlen=int(cfg.fps * 4))  # (time, pose)
    detector, misses = MissDetector(home), 0

    start_time = time.perf_counter()
    engine.resume()
    log.info("Rollout with miss recovery started")
    try:
        while not ctx.runtime.shutdown_event.is_set():
            self._tick(timer, new_cycle=interpolator.needs_new_action())
            if cfg.duration > 0 and (time.perf_counter() - start_time) >= cfg.duration:
                break
            with timer.section("observe"):
                obs = robot.get_observation()
            with timer.section("process_obs"):
                obs_processed = self._process_observation_and_notify(ctx.processors, obs)
            if self._handle_warmup(cfg.use_torch_compile, timer):
                continue

            step = base_mod.send_next_action(obs_processed, obs, ctx, interpolator, timer)

            # ---- miss detection ----
            now = time.perf_counter()
            pose = {k: float(v) for k, v in obs.items() if k.endswith(".pos")}
            history.append((now, pose))
            cmd = (step.get(TransitionKey.ACTION) or {}).get(GRIP) if step is not None else None
            if cmd is not None and GRIP in pose:
                close_t = detector.close_t
                event = detector.update(now, pose, float(cmd))
                if event == "grasp":
                    log.info("Grasp OK (gripper at %.1f)", pose[GRIP])
                elif event == "released":
                    log.info("Released (in the box)")
                elif event == "miss":
                    misses += 1
                    log.warning("MISS #%d (gripper closed to %.1f): backing off and retrying", misses, pose[GRIP])
                    back = next((p for t, p in history if t >= (close_t or now) - BACKOFF_S), history[0][1])
                    target = dict(back)
                    target[GRIP] = OPEN_TARGET
                    _move(robot, pose, target, MOVE_S)
                    engine.reset()
                    interpolator.reset()
                    history.clear()
                    timer.restart()
                    engine.resume()
            # ------------------------

            with timer.section("telemetry"):
                self._log_telemetry(obs_processed, step, ctx.runtime)
            if episode_ended(robot.inner):
                self._start_episode(robot, timer)
            with timer.section("query"):
                engine.pump_query(obs_processed)
            timer.wait()
    finally:
        log.info("Rollout with miss recovery ended (%d misses recovered)", misses)
        timer.log_run_summary()


base_mod.BaseStrategy.run = run_with_recovery

if __name__ == "__main__":
    from lerobot.scripts.lerobot_rollout import main

    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
