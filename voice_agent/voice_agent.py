#!/usr/bin/env python3
"""Jingle, Santa's packing elf: an ElevenLabs conversational agent that drives the SO-101 arm.

Run from the laptop/ folder (in Terminal.app, which has the microphone permission):

    uv run --with elevenlabs --with sounddevice python voice_agent.py --fake-robot      # voice, arm simulated
    uv run --with elevenlabs --with sounddevice python voice_agent.py                   # voice, real arm
    uv run --with elevenlabs python voice_agent.py --text --fake-robot              # type instead of speak
    uv run python voice_agent.py --selftest --fake-robot --fake-mosaico             # no ElevenLabs at all

Client tools exposed to the agent (they must also exist on the agent: see voice_agent_setup.py):
    pick(object)    start the trained policy for a figurine (`just rollout ...`), stop it after PICK_SECONDS
    stop()          SIGINT the rollout's whole process group right away (same as Ctrl+C)
    robot_status()  what the arm is doing now
    robot_stats()   our own recordings, queried from Mosaico over `ssh hackathon`

Safety: besides the agent's stop() tool, every user transcript is checked locally for a stop word and the arm is
stopped before the LLM even answers. In voice mode, pressing Enter in the terminal also stops the arm.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------------------------- config

def load_env(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines); real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_env(HERE / ".env")

# Folder with the repo's justfile and arm settings (laptop/ of hackathon-physical-education-vol1); `just rollout` runs there.
ROBOT_DIR = Path(os.path.expanduser(os.environ.get("VOICE_ROBOT_DIR", str(HERE))))
PICK_SECONDS = float(os.environ.get("VOICE_PICK_SECONDS", "30"))
# how long each job may move before lerobot is told to go home (counted from the first move)
JOB_SECONDS = {"snowman": float(os.environ.get("VOICE_SNOWMAN_SECONDS", "45")),
               "block_on_block": float(os.environ.get("VOICE_CUBE_SECONDS", str(PICK_SECONDS))),
               "push_tower": float(os.environ.get("VOICE_PUSH_SECONDS", str(PICK_SECONDS)))}
SSH_HOST = os.environ.get("VOICE_SSH_HOST", "hackathon")
TEAM_NAME = os.environ.get("TEAM_NAME", "pulp_friction")
MOSAICO_LOCATOR = os.environ.get("VOICE_MOSAICO_LOCATOR", f"{TEAM_NAME}_*")
# DRY_RUN=1 in .env simulates the arm unless --real is passed.
DRY_RUN = os.environ.get("DRY_RUN", "0").strip().lower() in ("1", "true", "yes")

# figurine -> (model folder, task sentence). Only the snowman is trained so far; add the others when they exist.
POLICIES: dict[str, tuple[str, str]] = {
    "snowman": (
        os.environ.get("VOICE_SNOWMAN_MODEL", "outputs/pulled/pick_snowman_act"),
        "Put the snowman in the box",
    ),
    "block_on_block": (
        os.environ.get("VOICE_CUBE_MODEL", "outputs/pulled/t3s1_fix_ft_n30"),
        "pick one cube and place it on top of another cube",
    ),
    "push_tower": (
        os.environ.get("VOICE_PUSH_MODEL", "outputs/pulled/t3push_ours_n20"),
        "push the tower 1 cm forward",
    ),
}


def normalize_object(text: str) -> str:
    """Map what the LLM passes ("the little snow man", "Snowmen") to a POLICIES key, else return it cleaned."""
    t = re.sub(r"[^a-z ]", " ", (text or "").lower())
    t = re.sub(r"\b(the|a|an|little|small|cute|toy|figurine|please|one|my|that|this)\b", " ", t)
    t = " ".join(t.split())
    if re.search(r"\bsnow ?m[ae]n\b", t):
        return "snowman"
    if re.search(r"\bpush", t):  # any "push ..." (the cubes, the tower, it): the push policy
        return "push_tower"
    # only "one block/cube on (top of) another": a tower or "stack all the cubes" is not what the policy learned
    if re.search(r"\b(cubes?|blocks?)\b", t) and re.search(r"\b(on|onto|top)\b", t) and "tower" not in t:
        return "block_on_block"
    return t


# Backup for the LLM: a clear spoken command starts the job on the laptop if the agent has not called pick() in time.
BACKUP_DELAY = float(os.environ.get("VOICE_BACKUP_DELAY", "4"))
_NEG = re.compile(r"\b(don'?t|do not|not|never|no|stop|how|why|what|did you)\b", re.IGNORECASE)
_SNOW = re.compile(r"\b(pack|pick|put|grab|place|do|get|bring)\b.*\bsnow ?m[ae]n\b", re.IGNORECASE)
_BLOCK = re.compile(r"\b(put|place|set|stack|move)\b.*\b(block|cube)s?\b.*\b(on|onto)\b.*\b(another|other|second|top|each)\b"
                    r"|\b(stack|pile)\b.*\b(block|cube)s?\b|\b(block|cube)s?\b.*\b(stack|pile)\b", re.IGNORECASE)
_PUSH = re.compile(r"\bpush(es|ing)?\b", re.IGNORECASE)
_MANY = re.compile(r"\b(tower|all|every|several|three|four|five|six|3|4|5)\b", re.IGNORECASE)


def command_intent(text: str) -> str | None:
    """'pack the snowman' -> snowman, 'put one block on another' -> block_on_block, 'push ...' -> push_tower."""
    if _NEG.search(text):
        return None
    if _SNOW.search(text):
        return "snowman"
    if _PUSH.search(text):
        return "push_tower"
    if _BLOCK.search(text) and not _MANY.search(text):
        return "block_on_block"
    return None


def refusal(obj: str) -> str:
    """Tool result for anything that is not the snowman: the arm does not move, the elf jokes its way out."""
    what = obj or "that"
    return (f"REFUSED: the arm did NOT move. Only packing the snowman, putting one block on another and pushing the tower are trained, not '{what}'. "
            f"Turn this down with ONE short, clever, festive joke about the {what} (vary it, never repeat a joke), "
            f"then offer the snowman, putting one block on another, or pushing the tower instead.")

# Words that stop the arm locally, without waiting for the LLM (English + Italian, the room is in Milan).
STOP_RE = re.compile(r"\b(stop+|halt|freeze|fermo|ferma|fermati|basta|careful)\b", re.IGNORECASE)

# Stand-in for `just rollout`: a process that "moves" until it receives SIGINT, like the real one.
FAKE_ROLLOUT = r"""
import os, sys, time
obj = sys.argv[1]
print(f"[fake arm] rollout started for {obj}, loading model...", flush=True)
try:
    time.sleep(float(os.environ.get("FAKE_LOAD_SECONDS", "2")))
    print("[fake arm] Base strategy control loop started", flush=True)
    import math
    task = float(os.environ.get("FAKE_TASK_SECONDS", "0"))  # >0: the fake arm comes home after this long
    t = 0.0
    while True:
        time.sleep(0.2); t += 0.2
        if task and t >= task:
            j = [1.0, -2.0, 1.5, 0.5, 0.0, 10.0]  # back near home, still
        elif t < 0.6:
            j = [0.0, 0.0, 0.0, 0.0, 0.0, 10.0]  # start pose
        else:
            j = [60 + 20 * math.sin(t * 3), -50, 40, 30 * math.sin(t * 2), 5, 40]  # working
        print("[voice-joints] " + " ".join(f"{v:.1f}" for v in j), flush=True)
except KeyboardInterrupt:
    print("[fake arm] got Ctrl+C, arm stopped and released", flush=True)
    sys.exit(0)
"""


# lerobot-rollout prints this once the model is loaded and the arm starts acting; picks are timed from here.
MOVING_MARKER = "control loop started"
LOAD_TIMEOUT = float(os.environ.get("VOICE_LOAD_TIMEOUT", "60"))

# Early finish: the policy never says "done", so watch the joints (printed by rollout_watch.py). Units are lerobot's
# normalised joint values (about -100..100). Measured on our episodes: a task moves the arm 120-160 away from its
# start pose; snowman episodes end 6-13 from it (back home), cube episodes end still but away from it.
DONE_AWAY = float(os.environ.get("VOICE_DONE_AWAY", "40"))      # shoulder must first leave its start value by this much
DONE_HOME_LIFT = float(os.environ.get("VOICE_DONE_HOME_LIFT", "25"))    # "folded back home": shoulder lift within this
DONE_HOME_ELBOW = float(os.environ.get("VOICE_DONE_HOME_ELBOW", "35"))  # ... and elbow within this of the start pose
DONE_STILL = float(os.environ.get("VOICE_DONE_STILL", "3"))     # "still" = every joint varies less than this
DONE_HOME_S = float(os.environ.get("VOICE_DONE_HOME_S", "1.0"))   # folded back home this long -> finished
DONE_STILL_S = float(os.environ.get("VOICE_DONE_STILL_S", "4"))   # still anywhere this long -> finished
DONE_MIN_S = float(os.environ.get("VOICE_DONE_MIN_S", "5"))       # never decide in the first seconds of moving
# Cube job: gripper value to open to before returning home (your demos release at 30-50; 1 = closed). 0 = off.
CUBE_OPEN_GRIPPER = os.environ.get("VOICE_CUBE_OPEN_GRIPPER", "45").strip()
CUBE_OPEN_GRIPPER = "" if CUBE_OPEN_GRIPPER in ("", "0") else CUBE_OPEN_GRIPPER
EARLY_FINISH = os.environ.get("VOICE_EARLY_FINISH", "1").strip() != "0"


class FinishDetector:
    """Feed joint samples; returns a reason once the arm has done its move and settled (home, or just still)."""

    def __init__(self):
        self.home: list[float] | None = None
        self.t0 = 0.0
        self.away = False
        self.home_since: float | None = None
        self.hist: deque[tuple[float, list[float]]] = deque()

    def feed(self, joints: list[float], t: float) -> str | None:
        arm = joints[:5]  # 5 arm joints, ignore the gripper
        if self.home is None:
            self.home, self.t0 = arm, t
            return None
        lift, elbow = arm[1] - self.home[1], arm[2] - self.home[2]
        if abs(lift) > DONE_AWAY:
            self.away = True
        # folded back: shoulder lowered and elbow bent back near the start pose. The policy's own rest pose differs
        # a bit from the exact start pose (wrist, pan), so only these two big joints are compared.
        folded = abs(lift) < DONE_HOME_LIFT and abs(elbow) < DONE_HOME_ELBOW
        if not folded:
            self.home_since = None
        elif self.home_since is None:
            self.home_since = t
        self.hist.append((t, arm))
        while self.hist and t - self.hist[0][0] > DONE_STILL_S + 0.5:
            self.hist.popleft()
        if not self.away or t - self.t0 < DONE_MIN_S:
            return None
        if self.home_since is not None and t - self.home_since >= DONE_HOME_S:
            return "the arm is back home"
        win = [a for ts, a in self.hist if t - ts <= DONE_STILL_S]
        if t - self.hist[0][0] >= DONE_STILL_S - 0.3 and len(win) >= 3 and \
                all(max(c) - min(c) <= DONE_STILL for c in zip(*win)):
            return "the arm stopped moving"
        return None


def log(tag: str, msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {tag:>6} | {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ arm

class Arm:
    """Runs one rollout subprocess at a time and can interrupt it like Ctrl+C."""

    def __init__(self, fake: bool, pick_seconds: float, on_event: Callable[[str], None] | None = None):
        self.fake = fake
        self.pick_seconds = pick_seconds  # None = per-job JOB_SECONDS
        self.on_event = on_event or (lambda text: None)
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.obj: str | None = None
        self.started_at = 0.0
        self.stop_reason: str | None = None
        self.moving_since: float | None = None
        self.moving = threading.Event()
        self.pending: str | None = None  # job to start once the current one has stopped (switching)
        self.camera = None  # set by run_agent: Camera or FakeCamera for before/after photos
        self.before_img = None
        # set by run_agent: (obj, before_img, elapsed) -> True if a photo check was sent to the agent
        self.on_check: Callable[[str, object, float], bool] | None = None
        # set by run_agent: (obj, before_img) -> sends the table photo to the agent while the model loads
        self.on_precheck: Callable[[str, object], None] | None = None
        self.last_request = 0.0  # when pick() last got a valid job, for the laptop-side backup
        self.tail: deque[str] = deque(maxlen=15)
        self.log_file = open(HERE / "voice_rollout.log", "a", buffering=1)

    def _command(self, obj: str) -> list[str]:
        if self.fake:
            return [sys.executable, "-u", "-c", FAKE_ROLLOUT, obj]
        model, task = POLICIES[obj]
        if not (ROBOT_DIR / model / "checkpoints" / "last").exists():
            raise FileNotFoundError(f"model {model} not found in {ROBOT_DIR} (run `just pull ...` first)")
        if EARLY_FINISH:
            try:  # exactly what `just rollout` would run, with lerobot-rollout swapped for our joint-reporting wrapper
                r = subprocess.run(["just", "--dry-run", "rollout", model, task], cwd=ROBOT_DIR,
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
                args = shlex.split((r.stderr or r.stdout).strip().splitlines()[-1])
                i = args.index("lerobot-rollout")
                return args[:i] + ["python", str(HERE / "rollout_watch.py")] + args[i + 1:]
            except Exception as e:  # noqa: BLE001
                log("arm", f"could not build the watched command ({e}); using plain `just rollout`")
        return ["just", "rollout", model, task]

    def seconds_for(self, obj: str | None) -> float:
        return self.pick_seconds or JOB_SECONDS.get(obj or "", PICK_SECONDS)

    def busy(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # -- tools --

    def pick(self, obj: str) -> str:
        obj = normalize_object(obj)
        if obj not in POLICIES:
            log("arm", f"REFUSED '{obj}' (not trained), arm stays still")
            return refusal(obj)
        with self.lock:
            self.last_request = time.time()
            if self.pending:
                if self.pending == obj:
                    return f"Already switching to the {obj} job; it starts as soon as the arm is free."
                self.pending = obj  # changed their mind again: the waiting thread picks up the newest wish
                return f"OK, switching to the {obj} job instead; it starts as soon as the arm is free."
            if self.busy():
                old, self.pending = self.obj, obj
                switching = True
            else:
                switching = False
        if switching:
            self.stop(f"switching to {obj}")
            threading.Thread(target=self._start_when_free, daemon=True).start()
            return (f"Switching: stopping the {old} job now (the arm first returns to its start pose), then starting "
                    f"the {obj} job; its model needs about 15-20 seconds to load before the arm moves.")
        return self._start(obj)

    def _start_when_free(self) -> None:
        proc = self.proc
        if proc is not None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        time.sleep(1.0)  # let the serial port and cameras be released
        with self.lock:
            obj, self.pending = self.pending, None
        if obj is None:
            return  # cancelled by a stop in the meantime
        result = self._start(obj)
        if not result.startswith("Starting"):
            self.on_event(f"[robot event] Could not start the {obj} job: {result}")

    def _start(self, obj: str) -> str:
        if self.camera is not None and not self.busy():
            self.before_img = self.camera.snap(obj, "before")  # ~1 s, before lerobot takes the cameras
        with self.lock:
            if self.busy():
                return f"Cannot start: the arm is still busy with the {self.obj} job."
            try:
                cmd = self._command(obj)
            except FileNotFoundError as e:
                return f"Cannot start: {e}."
            log("arm", f"START {obj}: {' '.join(cmd) if not self.fake else 'fake rollout'}")
            self.log_file.write(f"\n===== {time.ctime()} pick {obj} =====\n")
            # Own session = own process group, so stop() reaches just -> uv -> python like Ctrl+C does.
            self.proc = subprocess.Popen(
                cmd, cwd=ROBOT_DIR, stdin=subprocess.DEVNULL,
                env={**{k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")},
                     "HF_HUB_OFFLINE": "1",
                     # cube job: rollout_watch.py opens the gripper (releases the cube) before going home
                     "VOICE_OPEN_GRIPPER": CUBE_OPEN_GRIPPER if obj == "block_on_block" else ""}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                start_new_session=True,
            )
            self.obj, self.started_at, self.stop_reason = obj, time.time(), None
            self.moving_since, self.moving = None, threading.Event()
            self.tail.clear()
            proc, moving = self.proc, self.moving
        threading.Thread(target=self._pump, args=(proc, moving), daemon=True).start()
        threading.Thread(target=self._watch, args=(proc, obj, moving), daemon=True).start()
        if self.on_precheck is not None and self.before_img is not None:
            threading.Thread(target=self.on_precheck, args=(obj, self.before_img), daemon=True).start()
        return (f"Starting the {obj} job. The model needs about 15-20 seconds to load before the arm moves "
                f"(a [robot event] says when it starts moving), then the arm works for about "
                f"{self.seconds_for(obj):.0f} seconds and another [robot event] says when it is done.")

    def stop(self, reason: str = "asked to stop") -> str:
        with self.lock:
            proc = self.proc
            cancelled = None
            if not reason.startswith("switching"):
                cancelled, self.pending = self.pending, None  # a real stop also cancels a job waiting to start
            if proc is None or proc.poll() is not None:
                if cancelled:
                    log("arm", f"STOP ({reason}): cancelled the {cancelled} job before it started")
                    return f"Stopped: the {cancelled} job was cancelled before it started. Everything is still."
                return "The arm was not moving. Everything is still."
            if self.stop_reason is None:
                self.stop_reason = reason
            obj, elapsed = self.obj, time.time() - self.started_at
        log("arm", f"STOP ({reason}) after {elapsed:.1f}s")
        self.log_file.write(f"----- {time.ctime()} voice agent sends Ctrl+C: {reason} -----\n")
        self._interrupt(proc)
        threading.Thread(target=self._escalate, args=(proc,), daemon=True).start()
        return f"Stopped: interrupted the {obj} job after {elapsed:.0f} seconds. The arm is halting now."

    def status(self) -> str:
        with self.lock:
            if self.busy() and self.moving_since is None:
                return f"Loading the {self.obj} model, {time.time() - self.started_at:.0f}s so far; the arm has not moved yet."
            if self.busy():
                return (f"Moving: working on the {self.obj} job, {time.time() - self.moving_since:.0f}s "
                        f"of about {self.seconds_for(self.obj):.0f}s.")
            if self.obj is None:
                return f"Idle, nothing done yet. Mode: {'simulated arm' if self.fake else 'real arm'}."
            return f"Idle. Last job: {self.obj}, ended because: {self.stop_reason or 'process exited'}."

    # -- internals --

    @staticmethod
    def _signal(proc: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    def _rollout_pids(self, proc: subprocess.Popen) -> list[int]:
        """The python process running lerobot-rollout inside our group (not just/bash/uv around it)."""
        if self.fake:
            return [proc.pid]
        r = subprocess.run(["pgrep", "-g", str(proc.pid), "-lf", "lerobot-rollout|rollout_watch"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        pids = []
        for line in r.stdout.splitlines():
            pid, _, cmd = line.strip().partition(" ")
            if "python" in cmd.lower() and not cmd.startswith(("uv ", "bash", "just")):
                pids.append(int(pid))
        return pids

    def _interrupt(self, proc: subprocess.Popen) -> None:
        """ONE Ctrl+C to lerobot itself. Signalling the whole group made uv forward a second Ctrl+C, and lerobot
        answers a second one with "Force shutdown": torque off halfway back to the start pose (arm stops mid-air)."""
        pids = self._rollout_pids(proc)
        if not pids:
            log("arm", "lerobot process not found (still starting?), sending Ctrl+C to the whole group")
            self._signal(proc, signal.SIGINT)
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass

    def _escalate(self, proc: subprocess.Popen) -> None:
        # give lerobot time to drive the arm back to its start pose before forcing anything
        for sig, wait in ((signal.SIGTERM, 4.0 if self.fake else 25.0), (signal.SIGKILL, 3.0)):
            try:
                proc.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                log("arm", f"rollout still alive, sending {sig.name}")
                self._signal(proc, sig)

    def _pump(self, proc: subprocess.Popen, moving: threading.Event) -> None:
        assert proc.stdout is not None
        detector = FinishDetector() if EARLY_FINISH else None
        n = 0
        for line in proc.stdout:
            if line.startswith("[voice-joints]"):
                n += 1
                if n % 25 == 1:
                    self.log_file.write(line)  # one in 25 (every ~5 s) is enough for the log
                if detector is not None and moving.is_set() and self.stop_reason is None:
                    try:
                        joints = [float(x) for x in line.split()[1:]]
                    except ValueError:
                        continue
                    done = detector.feed(joints, time.time())
                    if done:
                        detector = None
                        log("arm", f"TASK DONE: {done}, {time.time() - (self.moving_since or time.time()):.0f}s after "
                                   f"the first move")
                        threading.Thread(target=self.stop, args=(f"task finished ({done})",), daemon=True).start()
                continue
            self.tail.append(line.rstrip())
            self.log_file.write(line)
            if not moving.is_set() and MOVING_MARKER in line:
                self.moving_since = time.time()
                moving.set()

    def _watch(self, proc: subprocess.Popen, obj: str, moving: threading.Event) -> None:
        # 1. wait for the model to load (or the process to die / be stopped)
        deadline = time.time() + LOAD_TIMEOUT
        while proc.poll() is None and not moving.is_set() and time.time() < deadline:
            moving.wait(0.2)
        if proc.poll() is None and not moving.is_set():
            self.stop(reason=f"model did not start within {LOAD_TIMEOUT:.0f}s")
        elif proc.poll() is None and self.stop_reason is None:
            log("arm", f"MOVING after {time.time() - self.started_at:.1f}s of loading")
            self.on_event(f"[robot event] The {obj} model is loaded and the arm is moving now.")
            # 2. let it work for pick_seconds, counted from the first move
            try:
                proc.wait(timeout=self.seconds_for(obj))
            except subprocess.TimeoutExpired:
                self.stop(reason="time is up")
        proc.wait()
        elapsed = time.time() - self.started_at
        reason = self.stop_reason
        log("arm", f"rollout ended (exit {proc.returncode}, {elapsed:.1f}s, reason: {reason or 'exited by itself'})")
        finished = reason == "time is up" or (reason or "").startswith("task finished")
        if finished and self.on_check is not None:
            # photo check: the agent looks at before/after and decides success or failure itself
            if self.on_check(obj, self.before_img, elapsed):
                return
        if finished:
            self.on_event(f"[robot event] The {obj} job finished after {elapsed:.0f} seconds. "
                          f"Check with the audience that it worked.")
        elif reason is None:
            last = " / ".join(list(self.tail)[-3:])[-300:]
            self.on_event(f"[robot event] The {obj} job ENDED UNEXPECTEDLY (crash or motor error) after {elapsed:.0f}s "
                          f"(exit code {proc.returncode}). Last output: {last}")
        # Stopped by the user: the agent already reacted to the stop, so stay quiet.


# --------------------------------------------------------------------------------------------- camera

CAMERA_INDEX = int(os.environ.get("VOICE_CAMERA_INDEX", "1"))  # overhead "front" camera (index 1 in the repo .env)
CHECKS_DIR = HERE / "checks"

# What success looks like from the overhead camera, per job. The snowman box is tall: once inside, the snowman is
# hidden by the box walls, so "gone from the table" is the success signal.
SUCCESS_CRITERIA = {
    "snowman": ("The snowman is a small WHITE figurine (white body, coloured hat/scarf), about thumb size. OTHER "
                "figurines may stand on the table and are NOT the snowman: a green Christmas tree, and a small DARK "
                "brown/black reindeer or bear. Step 1: find the WHITE snowman in BEFORE and note exactly where it "
                "stands (it is often at the very bottom edge of the photo). Step 2: look at that SAME spot and the "
                "rest of the table in AFTER and look only for something WHITE. SUCCESS = no white snowman anywhere "
                "on the table in AFTER (it is inside the red box, which is tall, so it is normal that you cannot see "
                "it inside). FAILURE = the white snowman is still visible on the table in AFTER (standing, moved, or "
                "lying down). The dark figurine and the tree staying where they were means nothing. Your "
                "report_result reason MUST start with 'BEFORE: white snowman at <place>, AFTER: ...'."),
    "block_on_block": ("The photo is ZOOMED IN on the cubes (same crop for BEFORE and AFTER). The cubes can be ANY "
                       "colour, and the colours may be mixed (red, yellow, dark blue, green, ...). The camera looks "
                       "down at an angle, so a stack of two cubes looks like a cube about twice as tall, the upper cube "
                       "sitting directly ON the lower one (often at the bottom edge of the photo, partly cut off). "
                       "First COUNT the cubes in BEFORE and AFTER, then look for a cube sitting ON another. "
                       "SUCCESS = you can SEE one cube resting on top of another (a double-height stack). "
                       "FAILURE = all cubes visible in AFTER stand separately (side by side or touching is NOT a "
                       "stack), or a cube lies tipped over. If a cube simply disappeared from the photo and you cannot "
                       "see a stack, it may have been dropped outside the camera view: report UNSURE. Your "
                       "report_result reason MUST start with the counts, like 'BEFORE: 4 cubes, AFTER: 3 cubes, ...'."),
}

SUCCESS_CRITERIA["push_tower"] = (
    "The photo is ZOOMED IN on the cubes (same crop for BEFORE and AFTER); cubes can be ANY colour. The job: push the "
    "tower (cubes stacked on each other) or the cubes a little (about 1 cm) forward, WITHOUT knocking it over. "
    "SUCCESS = in AFTER the tower/cubes are still standing as before but have moved a little (compare their position "
    "against the table edge and the other things in the photo). FAILURE = the tower fell over or came apart, or "
    "nothing moved at all. The move is small: if you cannot tell whether it moved, report UNSURE. Your report_result "
    "reason MUST start with what you see, like 'BEFORE: tower of 2 + 1 cube, AFTER: tower still standing, moved ...'.")

# Before starting: is there anything to work with? (checked while the model loads, before the arm moves)
TABLE_CHECK = {
    "snowman": ("Question: is the small WHITE snowman figurine (thumb size, coloured hat) on the table OUTSIDE the "
                "red box? A green Christmas tree or a dark reindeer/bear is NOT the snowman. If no white snowman is "
                "visible on the table, it is missing."),
    "push_tower": ("Question: is there a TOWER on the table, i.e. at least TWO cubes stacked ON each other (any "
                   "colour)? From this camera a tower looks like a cube about twice as tall, one cube sitting on top "
                   "of another. Cubes that only stand SEPARATELY on the table (side by side, touching, or in a row) are "
                   "NOT a tower: then answer object_present=false. Start your reason with what you see, like "
                   "'tower of 2 cubes + 1 loose cube' or 'no tower: 3 separate cubes'."),
    "block_on_block": ("Question: COUNT the cubes standing on the table (any colour, colours may be mixed; usually "
                       "there are 3). Answer object_present=true if there are at least TWO separate cubes (one to move "
                       "and one to stack it on). Cubes are often near the bottom edge of the photo; count those too. "
                       "Start your reason with the count, like '3 cubes: red, yellow, dark blue'."),
}


class Camera:
    """Grabs one frame from the overhead camera (needs the camera permission: run in Terminal.app)."""

    def __init__(self, index: int):
        self.index = index
        self.warned = False

    def snap(self, obj: str, when: str):
        try:
            import cv2
        except ImportError:
            if not self.warned:
                log("camera", "opencv not installed: run with `--with opencv-python` to enable the photo check")
                self.warned = True
            return None
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        frame = None
        if cap.isOpened():
            for _ in range(12):  # first frames are dark while auto-exposure settles
                ok, f = cap.read()
                if ok:
                    frame = f
        cap.release()
        if frame is None:
            log("camera", f"could not read camera {self.index} ({when}); check the camera permission and index")
        return frame


class FakeCamera:
    """Recorded overhead frames from our datasets, to test the photo check without a camera.
    mode 'success' returns the real AFTER frame, 'fail' returns the BEFORE frame again (nothing happened),
    'empty' starts from a table without the snowman (tests the table check)."""

    def __init__(self, mode: str):
        self.mode = mode

    def snap(self, obj: str, when: str):
        import cv2
        name = "snowman" if obj == "snowman" else "cube"
        pick = "after" if (when == "after" and self.mode == "success") or self.mode == "empty" else "before"
        return cv2.imread(str(CHECKS_DIR / f"sample_{name}_{pick}.jpg"))


def find_cubes(img) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, w, h) of cube-sized objects on the white table, ANY colour. Ignores whatever touches the left,
    top or right edge of the photo (the wall and background, and the arm, which comes in from the right)."""
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 70) | (hsv[..., 2] < 110)).astype(np.uint8) * 255  # coloured or dark = not white table
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        touches_edge = x <= 2 or y <= 2 or x + bw >= w - 2  # bottom edge allowed: cubes often sit there
        if 0.001 < area / (h * w) < 0.04 and not touches_edge and 0.4 < bw / bh < 2.5:
            boxes.append((x, y, bw, bh))
    return boxes


def zoom_on_cubes(before, after):
    """Crop both photos to the same box around the cubes (any colour), so a stack is big enough to see."""
    if before is None or after is None or before.shape != after.shape:
        return before, after
    boxes = find_cubes(before) + find_cubes(after)
    if not boxes:
        return before, after  # no cubes found: keep the full view
    h, w = before.shape[:2]
    pad = int(0.11 * w)
    x0 = max(0, min(b[0] for b in boxes) - pad)
    x1 = min(w, max(b[0] + b[2] for b in boxes) + pad)
    y0 = max(0, min(b[1] for b in boxes) - pad)
    y1 = min(h, max(b[1] + b[3] for b in boxes) + pad)
    # never zoom in more than ~2.7x, so the context stays readable
    min_w, min_h = int(0.375 * w), int(0.375 * h)
    if x1 - x0 < min_w:
        cx = (x0 + x1) // 2; x0, x1 = max(0, cx - min_w // 2), min(w, cx + min_w // 2)
    if y1 - y0 < min_h:
        cy = (y0 + y1) // 2; y0, y1 = max(0, cy - min_h // 2), min(h, cy + min_h // 2)
    return before[y0:y1, x0:x1], after[y0:y1, x0:x1]


def before_after_jpeg(before, after, zoom: bool = False) -> bytes:
    """One side-by-side JPEG: LEFT = before, RIGHT = after, labelled. zoom=True crops to the cubes."""
    import cv2
    import numpy as np
    if zoom:
        before, after = zoom_on_cubes(before, after)
    h = 480
    tiles = []
    for img, label in ((before, "BEFORE"), (after, "AFTER")):
        if img is None:
            img = np.full((h, 640, 3), 40, np.uint8)
        img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
        cv2.rectangle(img, (0, 0), (190, 50), (0, 0, 0), -1)
        cv2.putText(img, label, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(img)
    both = np.hstack([tiles[0], np.full((h, 8, 3), 255, np.uint8), tiles[1]])
    ok, buf = cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


# -------------------------------------------------------------------------------------------- mosaico

# `mosaico sequence ls -o csv` prints `name,tsmin,tsmax` (timestamps in ns), no header row.
FAKE_CSV = """pulp_friction_pick_snowman_episode_000000,0,38200000000
pulp_friction_pick_snowman_episode_000001,0,41000000000
pulp_friction_pick_snowman_episode_000002,0,35700000000
"""
FAKE_STAT = {"pick_snowman": "fps=30 | robot_type=so_follower | total_episodes=3 | total_frames=3447 | (SIMULATED DATA)"}

# Metadata keys from `mosaico sequence stat` worth telling the agent about (the rest is per-joint statistics).
STAT_KEYS = re.compile(r"(?:episode\.length|info\.fps|info\.robot_type|info\.total_episodes|info\.total_frames"
                       r"|info\.total_tasks|^dataset|^team|task)$")


class Mosaico:
    """Our own recordings in Mosaico, via `ssh hackathon` (Mosaico is only reachable from the cloud box)."""

    def __init__(self, fake: bool):
        self.fake = fake
        self.cache: str | None = None
        self.cached_at = 0.0
        self.lock = threading.Lock()

    def prefetch(self) -> None:
        threading.Thread(target=self.stats, daemon=True).start()

    def stats(self) -> str:
        with self.lock:  # one query at a time; a second caller gets the fresh cache
            if self.cache and time.time() - self.cached_at < 300:
                return self.cache
            started = time.time()
            try:
                result = self._build()
            except Exception as e:  # noqa: BLE001 - the agent should hear any failure in plain words
                log("data", f"mosaico query failed: {e}")
                return f"Could not reach the Mosaico data platform right now ({e})."
            self.cache, self.cached_at = result, time.time()
            log("data", f"mosaico stats ready in {time.time() - started:.1f}s")
            return result

    def _build(self) -> str:
        listing = FAKE_CSV if self.fake else self._ssh(f"mosaico sequence ls --locator '{MOSAICO_LOCATOR}' -o csv")
        seqs = []  # (line, name, dataset, seconds)
        for row in csv.reader(io.StringIO(listing.strip())):
            if len(row) < 3 or not (_is_number(row[1]) and _is_number(row[2])):
                continue  # header or junk
            name = row[0].strip()
            dataset = re.sub(rf"^{re.escape(TEAM_NAME)}_|_episode_\d+$|_\d+$", "", name)
            seqs.append((",".join(row[:3]), name, dataset, (float(row[2]) - float(row[1])) / 1e9))
        lines = [f"Source: Mosaico data platform, sequences matching '{MOSAICO_LOCATOR}' "
                 f"(each sequence = one demonstration episode recorded by teleoperation)."
                 + (" SIMULATED DATA." if self.fake else ""),
                 f"Total sequences: {len(seqs)}."]
        groups: dict[str, list] = {}
        for s in seqs:
            groups.setdefault(s[2], []).append(s)
        details = self._details([g[-1][0] for g in groups.values()]) if groups else {}
        for ds, items in groups.items():
            secs = [s[3] for s in items]
            lines.append(f"- dataset '{ds}': {len(items)} episodes, average {sum(secs) / len(secs):.1f} s "
                         f"(shortest {min(secs):.1f} s, longest {max(secs):.1f} s), "
                         f"{sum(secs) / 60:.1f} minutes of demonstrations in total.")
            if details.get(ds):
                lines.append(f"  dataset info: {details[ds]}")
        if not seqs:
            lines.append("No sequences found yet.")
        return "\n".join(lines)

    def _details(self, handler_lines: list[str]) -> dict[str, str]:
        """One `mosaico sequence stat` per dataset, in a single ssh round trip."""
        if self.fake:
            return FAKE_STAT
        script = " ; ".join(
            f"echo '@@@'; COLUMNS=4000 mosaico sequence stat '{h}' 2>&1 | tr -d '\\n' "
            f"| grep -oE '[A-Za-z_.]+=[^,\\[]+'" for h in handler_lines)
        try:
            out = self._ssh(script)
        except Exception as e:  # noqa: BLE001
            log("data", f"sequence stat failed: {e}")
            return {}
        result = {}
        for block in out.split("@@@")[1:]:
            kv = dict(l.split("=", 1) for l in block.strip().splitlines() if "=" in l)
            ds = kv.get("dataset") or kv.get("lerobot_dataset")
            keep = [f"{k.split('.')[-1]}={v.strip()}" for k, v in kv.items()
                    if STAT_KEYS.search(k) and "episode.length" not in k]
            if ds:
                result[re.sub(rf"^{re.escape(TEAM_NAME)}_", "", ds)] = " | ".join(keep)
        return result

    @staticmethod
    def _ssh(remote_cmd: str) -> str:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", SSH_HOST, remote_cmd],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=40,
        )
        if r.returncode != 0 and not r.stdout:
            raise RuntimeError((r.stderr or r.stdout).strip()[-300:] or f"ssh exit {r.returncode}")
        return r.stdout


def _is_number(v: str | None) -> bool:
    try:
        float(v)  # type: ignore[arg-type]
        return True
    except (TypeError, ValueError):
        return False



# ------------------------------------------------------------------------------------------------ audio

def make_audio_interface():
    """pyaudio if it is installed (needs Homebrew portaudio), else sounddevice (ships its own PortAudio)."""
    try:
        import pyaudio  # noqa: F401
        from elevenlabs.conversational_ai.default_audio_interface import DefaultAudioInterface
        return DefaultAudioInterface()
    except ImportError:
        return _sounddevice_interface()


def _sounddevice_interface():
    import queue

    import sounddevice as sd
    from elevenlabs.conversational_ai.conversation import AudioInterface

    class SoundDeviceAudioInterface(AudioInterface):
        """16 kHz mono int16 in and out, like the SDK's DefaultAudioInterface."""

        def start(self, input_callback):
            self.out_q: queue.Queue[bytes] = queue.Queue()
            self.stop_ev = threading.Event()
            self.peak = 0
            self.play_until = 0.0  # monotonic time when the audio already sent to the speaker ends
            # Echo gate: while the elf is speaking (and 0.5 s after), send silence instead of the mic, so the agent
            # does not hear itself through the speakers. With headphones set VOICE_ECHO_GATE=0 to allow barge-in.
            self.gate = os.environ.get("VOICE_ECHO_GATE", "1").strip() != "0"
            self.mic_muted = getattr(self, "mic_muted", False)  # --type: never listen, only speak
            mic = os.environ.get("VOICE_INPUT_DEVICE") or None
            spk = os.environ.get("VOICE_OUTPUT_DEVICE") or None

            def on_audio(indata, frames, t, status):
                data = bytes(indata)
                if self.peak == 0 and any(data):
                    self.peak = 1
                if self.mic_muted or (self.gate and (not self.out_q.empty() or time.monotonic() < self.play_until + 0.5)):
                    data = bytes(len(data))  # the elf is talking: feed silence
                input_callback(data)

            self.in_stream = sd.RawInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=4000,
                                               device=mic, callback=on_audio)
            self.spk = spk
            self.out_stream = self._open_output()
            self.in_stream.start()
            self.thread = threading.Thread(target=self._play, daemon=True)
            self.thread.start()
            mic_state = ("MIC OFF (typing mode)" if self.mic_muted
                         else f"echo gate {'ON (mic muted while the elf talks)' if self.gate else 'OFF'}")
            log("audio", f"mic: {sd.query_devices(mic or sd.default.device[0])['name']}, "
                         f"speaker: {sd.query_devices(spk or sd.default.device[1])['name']}, {mic_state}")
            threading.Timer(4.0, self._check_mic).start()

        def _check_mic(self):
            if not self.peak and not self.stop_ev.is_set():
                log("audio", "WARNING: the microphone delivers only silence. Check System Settings > Privacy & "
                             "Security > Microphone for this app, then restart.")

        def _open_output(self):
            st = sd.RawOutputStream(samplerate=16000, channels=1, dtype="int16", blocksize=1000, device=self.spk)
            st.start()
            return st

        def _play(self):
            while not self.stop_ev.is_set():
                try:
                    chunk = self.out_q.get(timeout=0.25)
                except queue.Empty:
                    continue
                now = time.monotonic()
                self.play_until = max(now, self.play_until) + len(chunk) / 2 / 16000  # 16 kHz int16 mono
                for attempt in range(3):
                    try:
                        if not self.out_stream.active:
                            raise sd.PortAudioError("output stream stopped")
                        self.out_stream.write(chunk)
                        break
                    except sd.PortAudioError as e:
                        if self.stop_ev.is_set():
                            return  # shutting down while the elf was still talking
                        # macOS audio hiccup (e.g. a camera being opened/closed by lerobot): reopen and replay
                        log("audio", f"speaker error ({e}); reopening the speaker and replaying")
                        try:
                            self.out_stream.close()
                        except Exception:  # noqa: BLE001
                            pass
                        time.sleep(0.2)
                        try:
                            self.out_stream = self._open_output()
                        except Exception as e2:  # noqa: BLE001
                            log("audio", f"could not reopen the speaker: {e2}")

        def stop(self):
            self.stop_ev.set()
            self.thread.join(timeout=2)
            for st in (self.in_stream, self.out_stream):
                st.stop()
                st.close()

        def output(self, audio: bytes):
            self.out_q.put(audio)

        def interrupt(self):
            try:
                while True:
                    self.out_q.get_nowait()
            except queue.Empty:
                pass
            self.play_until = time.monotonic()  # cut off: listen again right away

    return SoundDeviceAudioInterface()


# ------------------------------------------------------------------------------------------ agent glue

def run_agent(args: argparse.Namespace) -> None:
    from elevenlabs.client import ElevenLabs
    from elevenlabs.conversational_ai.conversation import ClientTools, Conversation as _SdkConversation

    class Conversation(_SdkConversation):
        """SDK fix: a typed or photo message makes the server send an "interruption" carrying the NEW turn's event id,
        and the SDK then drops all audio with an id <= that one, including the answer to that very message (the
        text was logged but never spoken). Keep dropping only audio of EARLIER turns."""

        def _handle_message_core(self, message, message_handler):
            result = super()._handle_message_core(message, message_handler)
            if message.get("type") == "interruption":
                self._last_interrupt_id = int(message["interruption_event"]["event_id"]) - 1
            return result

    api_key = os.environ.get("ELEVENLABS_API_KEY")
    agent_id = os.environ.get("ELEVENLABS_AGENT_ID")
    if not api_key:
        sys.exit("ELEVENLABS_API_KEY is missing: add it to laptop/.env")
    if not agent_id:
        sys.exit("ELEVENLABS_AGENT_ID is missing: run `python voice_agent_setup.py` first")

    conv_ref: dict[str, Conversation] = {}

    def robot_event(text: str) -> None:
        log("event", text)
        conv = conv_ref.get("c")
        if conv is not None:
            conv.send_user_message(text)  # makes the elf react out loud

    arm = Arm(fake=args.fake_robot, pick_seconds=args.pick_seconds, on_event=robot_event)
    mosaico = Mosaico(fake=args.fake_mosaico)
    mosaico.prefetch()  # warm the cache so "how did you learn?" answers instantly

    def tool(name: str, fn: Callable[[dict], str]) -> Callable[[dict], str]:
        def wrapped(params: dict) -> str:
            shown = {k: v for k, v in params.items() if k != "tool_call_id"}
            log("tool", f"{name}({shown})")
            t0 = time.time()
            result = fn(params)
            log("tool", f"{name} -> {result.splitlines()[0][:120]} [{(time.time() - t0) * 1000:.0f} ms]")
            return result
        return wrapped

    tools = ClientTools()
    last_user: dict[str, object] = {"text": "", "t": 0.0}  # filled by backup_start (voice and typed)

    def pick_tool(p: dict) -> str:
        """The agent's choice, unless the person's last sentence clearly names another job (e.g. it says "push")."""
        obj = normalize_object(str(p.get("object", "")))
        said = str(last_user["text"])
        intent = command_intent(said) if time.time() - float(last_user["t"]) < 20 else None
        if intent and intent != obj:
            log("tool", f"override: agent chose '{obj}', but '{said}' means '{intent}'")
            obj = intent
        return arm.pick(obj)

    tools.register("pick", tool("pick", pick_tool))
    tools.register("stop", tool("stop", lambda p: arm.stop("agent called stop")))
    tools.register("robot_status", tool("robot_status", lambda p: arm.status()))
    tools.register("robot_stats", tool("robot_stats", lambda p: mosaico.stats()))

    # ---- photo check: before/after overhead photo -> the agent judges success and says its line
    client = ElevenLabs(api_key=api_key)
    if args.fake_camera:
        arm.camera = FakeCamera(args.fake_camera)
    elif not args.no_camera:
        arm.camera = Camera(CAMERA_INDEX)
    CHECKS_DIR.mkdir(exist_ok=True)
    last_check: dict[str, str] = {}

    def send_photo(jpg: bytes, name: str, text: str) -> bool:
        conv = conv_ref.get("c")
        conv_id = getattr(conv, "_conversation_id", None)
        if conv is None or not conv_id:
            return False
        try:
            file_id = client.conversational_ai.conversations.files.create(
                conv_id, file=(name, jpg, "image/jpeg")).file_id
        except Exception as e:  # noqa: BLE001
            log("check", f"photo upload failed ({e})")
            return False
        conv.send_multimodal_message(text=text, file_ids=[file_id])
        return True

    def table_precheck(obj: str, before) -> None:
        import cv2
        ok, buf = cv2.imencode(".jpg", before, [cv2.IMWRITE_JPEG_QUALITY, 85])
        name = f"{time.strftime('%H%M%S')}_{obj}_table.jpg"
        (CHECKS_DIR / name).write_bytes(buf.tobytes())
        if send_photo(buf.tobytes(), name,
                      f"[robot event] Table check while the {obj} model loads (the arm has NOT moved yet). Attached: "
                      f"overhead camera photo of the table right now. {TABLE_CHECK[obj]} Call table_check with your "
                      f"answer. If it is missing, the laptop cancels the job before the arm moves: then make one short "
                      f"funny remark that there is nothing to do. If it is there, just say 2-4 cheerful words."):
            log("check", f"sent table photo {name} to the agent")

    def table_check(p: dict) -> str:
        present = str(p.get("object_present", "")).lower() in ("true", "1", "yes")
        reason = str(p.get("reason", ""))
        log("TABLE", f"{'object there' if present else 'NOTHING TO PICK'} ({reason})")
        if present:
            return ("OK, the job continues. Reply with only a tiny cheerful line (2-4 words, e.g. 'Snowman spotted!' "
                    "or 'Cubes in sight!'), then wait for the next robot event.")
        missing = {
            "snowman": "the snowman is not on the table",
            "block_on_block": "there are not enough cubes on the table",
            "push_tower": "there is no tower to push yet, only loose cubes (or nothing): the tower is not built",
        }.get(arm.obj or "", "there is nothing on the table to work with")
        hint = " Make it a fresh joke, never one you used before."
        if arm.busy():
            arm.stop("nothing to work with on the table")
            return (f"Cancelled before the arm moved, because {missing}. Now make ONE short funny remark about that."
                    + hint)
        return f"Nothing is running, because {missing}. Make ONE short funny remark about that." + hint

    tools.register("table_check", tool("table_check", table_check))

    def photo_check(obj: str, before, elapsed: float) -> bool:
        if arm.camera is None or before is None:
            return False
        time.sleep(0.5)  # lerobot has released the camera; let the arm settle at its start pose
        after = arm.camera.snap(obj, "after")
        if after is None:
            return False
        jpg = before_after_jpeg(before, after, zoom=(obj in ("block_on_block", "push_tower")))
        path = CHECKS_DIR / f"{time.strftime('%H%M%S')}_{obj}.jpg"
        path.write_bytes(jpg)
        last_check.update(obj=obj, photo=path.name)
        sent = send_photo(jpg, path.name,
                          f"[robot event] The {obj} job has ended after {elapsed:.0f} seconds and the arm is back at "
                          f"its start pose. Attached: overhead camera photo, LEFT half = BEFORE the job, RIGHT half = "
                          f"AFTER. {SUCCESS_CRITERIA[obj]} Compare carefully, call report_result with your verdict, "
                          f"then say a NEW funny line about the result."
                          + (" Your recent result lines (do NOT repeat or imitate them): "
                             + " | ".join(f'"{l}"' for l in verdict_lines) if verdict_lines else ""))
        if sent:
            log("check", f"sent before/after photo {path.name} to the agent")
        return sent

    arm.on_check = photo_check
    arm.on_precheck = table_precheck
    if arm.camera is not None:
        try:
            import cv2  # noqa: F401  (load now: the first import takes seconds)
            log("camera", f"photo check ON ({'recorded photos: ' + args.fake_camera if args.fake_camera else f'camera {CAMERA_INDEX}'})")
        except ImportError:
            log("camera", "photo check OFF: start with `--with opencv-python`")
            arm.camera = None

    def report_result(p: dict) -> str:
        ok = str(p.get("success", "")).lower() in ("true", "1", "yes")
        reason = str(p.get("reason", ""))
        obj = last_check.get("obj", arm.obj or "?")
        verdict = "SUCCESS" if ok else ("UNSURE" if reason.upper().startswith("UNSURE") else "FAILED")
        log("RESULT", f"{verdict}: {obj} ({reason})")
        with open(CHECKS_DIR / "results.csv", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{obj},{verdict.lower()},"
                    f"{last_check.get('photo', '')},\"{reason.replace(chr(34), chr(39))}\"\n")
        awaiting_verdict["on"] = True
        return (f"Recorded. Now say ONE brand-new funny {verdict.lower()} line (never one you used before), "
                f"with the result obvious in the first words.")

    tools.register("report_result", tool("report_result", report_result))

    recent_elf: deque[tuple[float, str]] = deque(maxlen=20)
    verdict_lines: deque[str] = deque(maxlen=6)  # the elf's recent verdict lines, so it never repeats itself
    awaiting_verdict = {"on": False}

    def on_elf(text: str) -> None:
        log("elf", text)
        if awaiting_verdict["on"] and text.strip(" .") and len(text) > 15:
            verdict_lines.append(text.strip()[:160])
            awaiting_verdict["on"] = False
        recent_elf.append((time.time(), text.lower()))

    def sounds_like_echo(text: str) -> bool:
        """True if most words of what the mic heard were just said by the elf (speaker -> mic)."""
        words = re.findall(r"[a-z']+", text.lower())
        said = set(re.findall(r"[a-z']+", " ".join(t for ts, t in recent_elf if time.time() - ts < 20)))
        return len(words) >= 6 and sum(w in said for w in words) / len(words) >= 0.6

    def backup_start(text: str) -> None:
        last_user.update(text=text, t=time.time())
        obj = command_intent(text)
        if obj is None:
            return
        if len(text.split()) > 10 or sounds_like_echo(text):
            log("backup", "ignored: long or sounds like the elf's own voice (echo)")
            return
        heard_at = time.time()

        def check() -> None:
            if arm.last_request >= heard_at:
                return  # the agent already started (or switched to) a job: nothing to do
            log("backup", f"agent did not call pick within {BACKUP_DELAY:.0f}s, starting {obj} from the laptop")
            result = arm.pick(obj)
            conv = conv_ref.get("c")
            if conv is not None:
                conv.send_contextual_update(f"The {obj} job was started directly from the voice command "
                                            f"(you did not call pick). Status: {result}")
        threading.Timer(BACKUP_DELAY, check).start()

    def on_user(text: str) -> None:
        log("you", text)
        if STOP_RE.search(text):
            if arm.busy():
                arm.stop("stop word heard")  # hard-wired: does not wait for the LLM round trip
            return
        backup_start(text)

    audio = None
    if not args.text:
        audio = make_audio_interface()
        if args.type:
            audio.mic_muted = True  # the elf still speaks, but only the keyboard is heard

    conv = Conversation(
        client,
        agent_id,
        requires_auth=True,
        audio_interface=audio,
        client_tools=tools,
        callback_agent_response=on_elf,
        callback_agent_response_correction=lambda orig, fixed: log("elf", f"(interrupted) {fixed}"),
        callback_user_transcript=on_user,
        callback_disconnect=lambda d: log("bye", f"disconnected: {d}"),
        callback_latency_measurement=(lambda ms: log("ping", f"{ms} ms")) if args.verbose else None,
    )
    conv_ref["c"] = conv

    def shutdown(*_: object) -> None:
        arm.stop("program exit")
        try:
            conv.end_session()
        except Exception:  # noqa: BLE001
            pass

    signal.signal(signal.SIGINT, lambda *_: shutdown())
    conv.start_session()
    mode = 'TEXT (typed, written replies)' if args.text else 'TYPE (typed, spoken replies, mic off)' if args.type else 'VOICE'
    log("ready", f"agent {agent_id}, {mode} mode, "
                 f"{'SIMULATED' if args.fake_robot else 'REAL'} arm. Ctrl+C quits.")

    if args.text or args.type:
        log("ready", "Type a message and press Enter. Typing 'stop' or an empty Enter stops the arm. 'quit' exits.")
        threading.Thread(target=_text_loop, args=(conv, arm, shutdown, backup_start), daemon=True).start()
    else:
        log("ready", "Press Enter at any time for an emergency stop of the arm.")
        threading.Thread(target=_enter_to_stop, args=(arm,), daemon=True).start()
    conv_id = conv.wait_for_session_end()
    arm.stop("program exit")
    log("bye", f"conversation id: {conv_id}")


def _text_loop(conv, arm: Arm, shutdown: Callable[[], None], on_line: Callable[[str], None]) -> None:
    for line in sys.stdin:
        line = line.strip()
        if line in ("quit", "exit"):
            break
        if not line:
            if arm.busy():
                log("key", "empty Enter: emergency stop")
                arm.stop("Enter key pressed")
            continue
        if line:
            if STOP_RE.search(line):
                if arm.busy():
                    arm.stop("stop word typed")
            else:
                on_line(line)
            conv.send_user_message(line)
    shutdown()


def _enter_to_stop(arm: Arm) -> None:
    for _ in sys.stdin:
        log("key", "Enter pressed: emergency stop")
        arm.stop("Enter key pressed")


# ------------------------------------------------------------------------------------------- selftest

def selftest(args: argparse.Namespace) -> None:
    """Exercise the tools without ElevenLabs: start, stop mid-move, timeout finish, stats."""
    events: list[str] = []
    arm = Arm(fake=args.fake_robot, pick_seconds=3, on_event=lambda t: (events.append(t), log("event", t)))
    checks: list[tuple[str, bool]] = []

    for thing in ("christmas tree", "the tree", "bear with santa hat", "my phone"):
        log("test", arm.pick(thing))
        checks.append((f"refuses {thing!r}, arm still", arm.proc is None))
    for said, want in [("push_tower", "push_tower"), ("push the cubes", "push_tower"), ("block_on_block", "block_on_block"), ("put one block on another", "block_on_block"), ("one cube on top of another cube", "block_on_block"), ("build a tower", "build tower"), ("stack the cubes", "stack cubes"), ("snowman", "snowman"), ("The little Snow Man", "snowman"), ("snowmen", "snowman"), ("tree", "tree")]:
        checks.append((f"{said!r} -> {want}", normalize_object(said) == want))
    log("test", arm.pick("the Snowman"))
    checks.append(("pick starts", arm.busy()))
    log("test", arm.pick("snowman"))
    log("test", arm.status())
    time.sleep(1.2)
    t0 = time.time()
    log("test", arm.stop("selftest stop"))
    arm.proc.wait(timeout=10)
    checks.append((f"stop halts the process ({time.time() - t0:.2f}s)", time.time() - t0 < 5))
    time.sleep(0.3)
    checks.append(("no event after user stop", not events))

    log("test", arm.pick("snowman"))
    time.sleep(6.5)
    checks.append(("timeout finish sends event", any("finished" in e for e in events)))
    log("test", arm.status())

    for said, want in [("Pack the snowman!", "snowman"), ("can you put the snowman in the box", "snowman"),
                       ("Put one block on another", "block_on_block"), ("place a cube on top of the other cube", "block_on_block"),
                       ("build a tower", None), ("put all the blocks on top of each other", None),
                       ("stack cube", "block_on_block"), ("stack the cubes", "block_on_block"),
                       ("pile the blocks", "block_on_block"), ("place cube on top of each other", "block_on_block"),
                       ("stack three cubes", None),
                       ("push", "push_tower"), ("push the cubes", "push_tower"), ("push the tower", "push_tower"),
                       ("can you push it forward", "push_tower"), ("don't push the tower", None),
                       ("pack the tree", None), ("how did you learn the snowman?", None), ("don't pack the snowman", None)]:
        checks.append((f"intent {said!r} -> {want}", command_intent(said) == want))
    log("test", arm.pick("block_on_block"))
    time.sleep(3)  # loading done, moving
    log("test", arm.pick("snowman"))  # asked for something else mid-job
    time.sleep(5)
    checks.append(("switching mid-job starts the new job", arm.busy() and arm.obj == "snowman"))
    log("test", arm.pick("block_on_block"))  # switch again ...
    log("test", arm.stop("selftest stop"))   # ... and stop: must cancel the pending job
    time.sleep(4)
    checks.append(("stop cancels a pending switch", not arm.busy()))

    for text, want in [("Stop!", True), ("ok STOP now", True), ("fermati", True),
                       ("pack the snowman", False), ("unstoppable", False)]:
        checks.append((f"stop word {text!r} -> {want}", bool(STOP_RE.search(text)) == want))

    stats = Mosaico(fake=args.fake_mosaico).stats()
    print(stats)
    checks.append(("mosaico stats returned", "Total sequences" in stats))

    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake-robot", action="store_true", help="simulate the arm (no `just rollout`)")
    ap.add_argument("--real", action="store_true", help="drive the real arm even if DRY_RUN=1 in .env")
    ap.add_argument("--fake-mosaico", action="store_true", help="canned data instead of `ssh hackathon mosaico ...`")
    ap.add_argument("--text", action="store_true", help="type to the agent, written replies only (no audio)")
    ap.add_argument("--type", action="store_true", help="type to the agent, the elf answers out loud; microphone off")
    ap.add_argument("--pick-seconds", type=float, default=None,
                    help="override the run time of every job (default: VOICE_SNOWMAN_SECONDS / VOICE_CUBE_SECONDS)")
    ap.add_argument("--selftest", action="store_true", help="test the tools locally, no ElevenLabs needed")
    ap.add_argument("--no-camera", action="store_true", help="no before/after photo check")
    ap.add_argument("--fake-camera", choices=["success", "fail", "empty"], help="test the photo check with recorded frames")
    ap.add_argument("-v", "--verbose", action="store_true", help="print latency pings")
    args = ap.parse_args()
    args.fake_robot = args.fake_robot or (DRY_RUN and not args.real)
    selftest(args) if args.selftest else run_agent(args)


if __name__ == "__main__":
    main()
