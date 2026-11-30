# Voice-controlled robot arm with imitation learning

An **SO-101 robot arm** that learns pick-and-place, stacking and pushing from human demonstrations
(**LeRobot ACT** policies), reuses other teams’ robot data through **Mosaico**, and is driven by voice through an
**ElevenLabs** agent that checks its own work with a camera.

Built in two days by team **pulp_friction** at **Physical Education Vol. 1**, the Mosaico physical AI hackathon
at Albert School, Milan (27–29 November 2026).

**Team:** Sanaz Motie · Ana Vuksanovic · Gabriele Boscarini

This repo holds only what we wrote. It builds on the official hackathon repo,
[mosaico-labs/hackathon-physical-education-vol1](https://github.com/mosaico-labs/hackathon-physical-education-vol1),
which has the setup, recording, training and Mosaico commands. Set that up first.

## What we built

| | What the robot does | How |
|---|---|---|
| **Task 1** | Picks up a snowman figurine and places it in a box | ACT imitation-learning policy trained on our own demonstrations |
| **Task 3** | Stacks cubes, then pushes the tower 1 cm | Split into short skills, each with its own ACT policy; our data merged with another team’s through Mosaico |
| **Jingle** | Drives the robot by voice and explains itself | ElevenLabs conversational agent with client tools on the robot laptop |

### Task 1: snowman in the box
1. Set up the arms, cameras and cloud GPU.
2. **v2 (51 demos):** found the snowman, but stalled at home for 10–20 s and grasped about 2 cm off.
3. **Trim:** the stall came from still frames at the start of every demo. `trim_idle.py` cuts them.
4. **v4:** 30k training steps on clean, trimmed demos, with colour-only image augmentation.
5. **Recovery demos:** DAgger didn’t fix the 2 cm miss. Demos that start from a wrong position and recover did:
   20 weren’t enough, **50 worked**.

### Task 3: cube tower
| Skill | Data | Status |
|---|---|---|
| 1 · cube on cube | 66 ours + 40 from lost-in-actuation = 106 episodes, then fine-tuned with 30 recovery demos | used |
| 2 · third cube on top | 79 ours + 50 from lost-in-actuation = 129 episodes | still training, not tested |
| 3 · push the tower 1 cm | 25 ours + 40 from lost-in-actuation = 65 episodes | used |

**Merging data through Mosaico:** find other teams’ datasets with the `mosaico` CLI → check they match our setup
(camera names, image size, joint calibration, fps, task) → extract them and rename their `top` camera to `front` →
merge with ours under one task sentence and trim the idle starts. We talked with lost-in-actuation and worked on
it together.

**Fine-tuning skill 1:** train the base model on the merged data → watch where it fails on the robot → record 30
demos that start in those mistakes and correct them → fine-tune from the base weights (recoveries counted twice,
8k steps, about 50 minutes). It helped.

### Jingle, the voice agent
- **Checks the table before starting:** a photo from the overhead camera confirms the snowman or cubes are there,
  or the job is cancelled before the arm moves.
- **Checks its own result:** compares before and after photos and says whether the task worked.
- **Repeats on request:** “do it again” runs the same job again.
- **Stops instantly:** stop words (“stop”, “wait”, “fermo”, …) halt the arm locally, before the LLM even answers.
- **Understands many phrasings** and ignores the team talking among themselves (`skip_turn` tool).
- **Knows its data:** “How did you learn?” is answered with real episode counts read live from Mosaico.

Agent: ElevenLabs Agents (speech-to-text → Gemini 2.5 Flash → Flash TTS). Tools: `pick`, `stop`, `robot_status`,
`robot_stats`, `table_check`, `report_result`, `skip_turn`. Details in [voice_agent/VOICE_README.md](voice_agent/VOICE_README.md).

## What’s in this repo

```
data_tools/
  to_jpeg.py         PNG → JPEG q90 for LeRobot image datasets (about 6x smaller), incremental: only new episodes
  trim_idle.py       removes the motionless frames at the start of every episode
  epcheck.py         per-episode check: length, active span, idle tail, gripper closes
  previews.py        4x-speed MP4 preview per episode, for reviewing a batch
  fix_pipeline.sh    trim → convert → check → upload, for one batch of episodes
robot_tools/
  rollout_recover.py rollout that backs off and retries when the gripper closes on nothing
  rollout_mirror.py  rollout where the leader arm follows the follower, to record corrections
laptop/
  justfile-additions.just   our extra `just` recipes (rollout with fps, dagger, rollout-recover, mirror)
voice_agent/
  voice_agent.py, voice_agent_setup.py, rollout_watch.py, voice_prompt.md, VOICE_README.md, .env.example
```

Copy the scripts into the `laptop/` folder of the official repo and run them from there with `uv run`.

## Setup for the voice agent
1. Copy `voice_agent/.env.example` to `laptop/.env` and add your own ElevenLabs API key. **Never commit `.env`.**
2. `uv run --with elevenlabs python voice_agent_setup.py` creates the agent and its tools.
3. `uv run --with elevenlabs --with sounddevice python voice_agent.py --fake-robot` to talk to it with the arm simulated.

## What we learned
- **Data quality beats everything.** Idle frames at the start of demos taught the robot to freeze.
- **Teach recovery, not only success.** Demos that start from a mistake need volume: 50, not 20.
- **Not every trick helps.** DAgger didn’t fix our grasp offset; rotation and shift augmentation hurt precision.
- **Shared data is powerful, but check it first.** Cameras, calibration and image sizes must match.
- **Voice needs a safety layer** that doesn’t wait for the LLM.

## Thanks
To Mosaico, ElevenLabs, the mentors and Albert School for the opportunity to be there and learn.
