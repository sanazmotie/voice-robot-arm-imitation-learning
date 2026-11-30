# Jingle, the packing elf: ElevenLabs voice layer (team pulp_friction)

Files (copy all four into the repo's `laptop/` folder):

| File | What it is |
|---|---|
| `voice_agent.py` | Runs the conversation on the laptop: mic, speaker, client tools, hard-wired stop |
| `voice_agent_setup.py` | Creates or updates the agent and its 4 tools on ElevenLabs (run again after editing the prompt) |
| `voice_prompt.md` | The elf's personality and rules (the system prompt) |
| `VOICE_README.md` | This file |

## How it works

```
headset mic ──► ElevenLabs agent (ASR → gemini-2.5-flash → Flash TTS) ──► headset/speaker
                     │ client tool calls over the websocket
                     ▼
voice_agent.py on the laptop
  pick("snowman")  → `just rollout outputs/pulled/pick_snowman_act "Put the snowman in the box"`
                     in its own process group; SIGINT after VOICE_PICK_SECONDS (default 30)
                     → "[robot event] pick finished" goes back to the agent, which reacts out loud
  stop()           → SIGINT to the whole rollout group (= Ctrl+C), then SIGTERM/SIGKILL if it hangs
  robot_status()   → moving or idle, for how long
  robot_stats()    → `ssh hackathon mosaico sequence ls/stat` → episodes per dataset, durations, fps, frames
                     (fetched once at startup and cached 5 min, so the answer is instant)
Safety net: every user transcript is checked for stop words (stop, halt, freeze, wait, careful, fermo,
basta, ...) and the arm is stopped locally BEFORE the LLM answers. Pressing Enter in the terminal also stops it.
```

## One-time setup

1. Claim the ElevenLabs Creator code and create an API key on elevenlabs.io (you do this).
2. Open `laptop/.env` in an editor and add the line `ELEVENLABS_API_KEY=...` yourself (never paste the key in chat).
3. Audio uses `sounddevice` (it bundles PortAudio; no Homebrew needed). Optional: `VOICE_INPUT_DEVICE` / `VOICE_OUTPUT_DEVICE` in `.env` pick a device by name, e.g. your headset.
4. Create the agent (writes `ELEVENLABS_AGENT_ID` into `.env` and the ids into `voice_agent_ids.json`):
   ```bash
   uv run --with elevenlabs python voice_agent_setup.py
   ```
   Options: `--voice-id <id>` (pick a fun elf voice in the ElevenLabs voice library),
   `--tts eleven_v3_conversational` (more emotion, a bit more latency), `--llm gemini-2.5-flash`.

## Running (in Terminal.app: it has the microphone permission, the Claude app does not)

Tools only, no ElevenLabs, no robot (takes 5 seconds):
```bash
uv run --with elevenlabs python voice_agent.py --selftest --fake-robot
```
Talk to it with the arm simulated (works while the arm is busy recording):
```bash
uv run --with elevenlabs --with sounddevice python voice_agent.py --fake-robot
```
Type instead of speak (debug the prompt without a headset):
```bash
uv run --with elevenlabs python voice_agent.py --text --fake-robot
```
Real arm (after `just pull outputs/train/pick_snowman_act`; never while `just record` or `just teleop` runs):
```bash
uv run --with elevenlabs --with sounddevice python voice_agent.py --real
```

**`DRY_RUN=1` in `.env` simulates the arm** (current setting). For the real arm add `--real`, or set `DRY_RUN=0`.
`TEAM_NAME` sets the Mosaico search (`<team>_*`), `LANGUAGE` the agent language, `ELEVENLABS_VOICE_ID` the voice.
English agents must use the `eleven_flash_v2` voice model (ElevenLabs rule); the setup script picks it automatically.

Handy env settings in `.env`: `VOICE_PICK_SECONDS=30` (how long one pick runs), `VOICE_SNOWMAN_MODEL=outputs/pulled/pick_snowman_v2_act`
(switch to the v2 model), `VOICE_MOSAICO_LOCATOR=pulp_friction_*`. The rollout's output goes to `voice_rollout.log`.

Optional `justfile` recipe:
```
voice *ARGS:
    uv run --with elevenlabs --with sounddevice python voice_agent.py {{ARGS}}
```

## Before the demo: check list

- [ ] Run `--selftest` without `--fake-robot` once with the arm clear: the snowman rollout starts, and Ctrl+C-style stop works on the real arm.
      Check what the arm does on SIGINT (does it hold or go limp?), so nobody is surprised.
- [ ] Time a good pick and set `VOICE_PICK_SECONDS` a few seconds longer than that.
- [ ] Say "stop" during a real pick and watch the log: `stop word heard` should appear right after your words.
- [ ] Headset volume up; laptop on power; `ssh hackathon` works (or the stats answer will say the server is down).
- [ ] Run the setup script once more if you edited `voice_prompt.md`.

## 2-minute demo script (for judging)

| Time | Who | Line / action | Shows the judges |
|---|---|---|---|
| 0:00 | Teammate | "Meet Jingle. Everything you'll see is driven by voice only; nobody touches the robot." Start `voice_agent.py`. | Rules: voice is not intervention |
| 0:10 | Jingle | Greets: "Ho ho hello! I'm Jingle..." | Personality, natural speech |
| 0:20 | Teammate | "Jingle, can you pack the Christmas tree?" | Handles requests it can't do |
| 0:25 | Jingle | Admits it only learned the snowman, offers it | Honest, no hallucinated action |
| 0:30 | Teammate | "OK, pack the snowman!" | **Voice drives the robot** |
| 0:35–1:05 | Arm | Picks the snowman. Mid-move ask: "What are you doing?" (robot_status) | Real-time dialogue while acting |
| 1:05 | Jingle | Reacts to `[robot event]`: "Ta-da, snowman in the box!" | Robot reports back on its own |
| 1:10 | Teammate | "How did you learn to do that? How many times did you practise?" | **Robot queries its own Mosaico data** |
| 1:15 | Jingle | Answers with real episode counts and durations from Mosaico | Data integration |
| 1:30 | Teammate | "Pack it again!" ... then, mid-move, while Jingle is talking: "**Stop!**" | **Interruption handling** |
| 1:35 | Arm + Jingle | Arm halts at once (local stop word, no LLM wait); Jingle stops talking, then confirms | Low latency, safety |
| 1:45 | Teammate | Point at the terminal log: tool calls, timings, `stop word heard` | Agentic depth, not just TTS |

Talking points: the agent is ElevenLabs Agents with 4 client tools running on the robot laptop; the stop path
has two layers (local stop word in under 100 ms after the transcript + the agent's `stop()` tool); the answers
about training come live from Mosaico, not from the prompt.

## Ideas if time is left

- `look()` tool: grab a frame from the overhead camera (index 1) and send it to the agent as a multimodal message,
  so Jingle can say whether the snowman is really in the box (needs a file upload, then `send_multimodal_message`).
- Add the tree and bear to `POLICIES` in `voice_agent.py` as soon as those policies are trained.

## Success check (camera)

Before each job the overhead camera (index 1, `VOICE_CAMERA_INDEX`) takes a photo, and again once the arm is back
home. The side-by-side BEFORE/AFTER photo is sent into the conversation; the agent judges it, calls `report_result`
(logged as `RESULT | SUCCESS/FAILED` and in `checks/results.csv`) and says one of two fixed lines:

- every verdict is a new funny line (never repeated: the recent ones are sent along with each photo),
  with the result obvious in the first words; unsure = it asks the audience.

Before each job, while the model loads (~10 s, the arm has not moved yet), the agent also checks the table photo:
no snowman / fewer than two cubes cancels the job. Cube photos are zoomed in on the green cubes.
Run time per job: `VOICE_SNOWMAN_SECONDS` (default 45) and `VOICE_CUBE_SECONDS` (default 30).

Photos are saved in `checks/`. Needs `--with opencv-python` and the camera permission (Terminal.app).
`--no-camera` turns it off; `--fake-camera success|fail` tests it with recorded frames.

## Typing instead of speaking

`--type`: you type at the keyboard, the microphone is ignored, and Jingle still answers out loud.
`stop` or an empty Enter stops the arm, `quit` exits. (`--text` = typed in, written replies only, no audio.)

## Cube job: release before going home

When the cube job ends (task finished, time up, or stop), the arm first opens its gripper where it is (to 45,
`VOICE_CUBE_OPEN_GRIPPER`; your demos release at 30-50, 1 = closed), then goes home with it open, then restores the
gripper. Done by `rollout_watch.py` replacing lerobot's return-home step. `VOICE_CUBE_OPEN_GRIPPER=0` turns it off.

## Push job

Any request with the word "push" ("push", "push the cubes", "push the tower") runs
`just rollout outputs/pulled/t3push_ours_n20 "push the tower 1 cm forward"` (`VOICE_PUSH_MODEL`, run time
`VOICE_PUSH_SECONDS`, default 30, early finish as for the other jobs). The table check asks for a tower or cubes;
the verdict checks that the tower is still standing and moved a little (a 1 cm move can be hard to see: then UNSURE).
