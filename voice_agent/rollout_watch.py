"""Run `lerobot-rollout` unchanged, plus two small additions for the voice agent:

1. print the follower's joint positions ~5 times per second, so voice_agent.py can see when the task is finished;
2. if VOICE_OPEN_GRIPPER is set (the cube job), when lerobot returns the arm home at the end, first open the
   gripper where the arm is (releasing the cube), then go home with the gripper open, then restore the gripper.

voice_agent.py starts this instead of `lerobot-rollout` (same arguments, run with the repo's `uv run python`).
Output line format:  [voice-joints] shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper
"""

import os
import sys
import time

from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.rollout.strategies.core import RolloutStrategy

_original_get_observation = SOFollower.get_observation
_original_return_home = RolloutStrategy.return_to_initial_position
_last = [0.0]


def _get_observation_and_report(self, *args, **kwargs):
    obs = _original_get_observation(self, *args, **kwargs)
    now = time.monotonic()
    if now - _last[0] >= 0.2:
        _last[0] = now
        try:
            joints = [float(v) for k, v in obs.items() if k.endswith(".pos")]
            print("[voice-joints] " + " ".join(f"{j:.1f}" for j in joints), flush=True)
        except Exception:  # never let the reporting break the robot
            pass
    return obs


def _glide(robot, start: dict, goal: dict, seconds: float, fps: int) -> None:
    steps = max(int(seconds * fps), 1)
    for i in range(1, steps + 1):
        t = i / steps
        robot.send_action({k: start[k] * (1 - t) + goal[k] * t for k in start})
        time.sleep(1 / fps)


def make_open_then_home(open_value: float):
    """Replacement for RolloutStrategy.return_to_initial_position: open gripper, go home open, restore gripper."""

    def open_then_home(hw, duration_s: float = 3.0, fps: int = 50) -> bool:
        robot = hw.robot_wrapper
        target = hw.initial_position
        if getattr(robot, "hardware_failure", None) is not None or not target or "gripper.pos" not in target:
            return _original_return_home(hw, duration_s, fps)
        try:
            obs = robot.get_observation()
            here = {k: float(obs[k]) for k in target}
            opened = max(open_value, here["gripper.pos"])
            print(f"[voice] opening the gripper ({here['gripper.pos']:.0f} -> {opened:.0f}) before going home",
                  flush=True)
            # 1. open in place: only the gripper moves, so the cube is released where it is
            _glide(robot, here, {**here, "gripper.pos": opened}, 0.8, fps)
            time.sleep(0.4)
            # 2. go home with the gripper kept open
            _glide(robot, {**here, "gripper.pos": opened}, {**target, "gripper.pos": opened}, duration_s, fps)
            # 3. at home, put the gripper back where it started
            _glide(robot, {**target, "gripper.pos": opened}, dict(target), 0.6, fps)
            print("[voice] back home", flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[voice] open-gripper return failed ({e}); using lerobot's normal return", flush=True)
            return _original_return_home(hw, duration_s, fps)

    return open_then_home


def install() -> None:
    SOFollower.get_observation = _get_observation_and_report
    open_value = os.environ.get("VOICE_OPEN_GRIPPER", "").strip()
    if open_value:
        RolloutStrategy.return_to_initial_position = staticmethod(make_open_then_home(float(open_value)))


if __name__ == "__main__":
    install()
    from lerobot.scripts.lerobot_rollout import main

    sys.argv[0] = "lerobot-rollout"
    sys.exit(main())
