#!/usr/bin/env python3
"""Create (or update) the "Jingle the elf" agent and its 4 client tools on ElevenLabs.

    uv run --with elevenlabs python voice_agent_setup.py                  # create, or update if already created
    uv run --with elevenlabs python voice_agent_setup.py --tts eleven_v3_conversational --voice-id <id>

Reads ELEVENLABS_API_KEY from laptop/.env. Saves the ids to voice_agent_ids.json and appends
ELEVENLABS_AGENT_ID=... to .env (if it is not there yet), so voice_agent.py finds the agent.
Re-run it after editing voice_prompt.md: it updates the same agent in place.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS_FILE = HERE / "voice_agent_ids.json"
ENV_FILE = HERE / ".env"
sys.path.insert(0, str(HERE))
from voice_agent import load_env  # noqa: E402  (also loads .env)

NO_PARAMS = {"type": "object", "properties": {}, "required": []}

TOOLS = [
    {
        "name": "pick",
        "description": "Start a trained robot policy: object='snowman' packs the snowman into the box, "
                       "object='block_on_block' puts ONE block on top of ONE other block (any stacking request), "
                       "object='push_tower' pushes the tower/cubes about 1 cm forward (any request with the word push). "
                       "Returns at once; "
                       "the model loads for about 15-20 seconds, then the arm moves for about 30 seconds. "
                       "[robot event] messages report when it starts moving and when it ends. "
                       "Only 'snowman', 'block_on_block' and 'push_tower' are trained (no building towers, no stacking several); for anything else do not call it, just joke and decline.",
        "parameters": {
            "type": "object",
            "properties": {"object": {"type": "string", "description": "'snowman', 'block_on_block' or 'push_tower'."}},
            "required": ["object"],
        },
        "expects_response": True,
        "response_timeout_secs": 10,
        "pre_tool_speech": "auto",
    },
    {
        "name": "stop",
        "description": "Immediately stop the robot arm. Call this the moment anyone says stop, wait, halt, freeze, "
                       "careful, or sounds alarmed. Never delay it.",
        "parameters": NO_PARAMS,
        "expects_response": True,
        "response_timeout_secs": 5,
        "pre_tool_speech": "off",
    },
    {
        "name": "robot_status",
        "description": "What the robot arm is doing right now (moving or idle, which object, how long).",
        "parameters": NO_PARAMS,
        "expects_response": True,
        "response_timeout_secs": 5,
    },
    {
        "name": "robot_stats",
        "description": "Query the Mosaico data platform for the robot's own training recordings: number of "
                       "demonstration episodes per dataset, durations, metadata. Use it to answer how the robot "
                       "learned or how much it practised.",
        "parameters": NO_PARAMS,
        "expects_response": True,
        "response_timeout_secs": 30,
        "pre_tool_speech": "force",
    },
    {
        "name": "table_check",
        "description": "Answer the table check: after looking at the photo of the table taken while the model loads, "
                       "say whether the object for the job is there. If not, the laptop cancels the job before the arm moves.",
        "parameters": {
            "type": "object",
            "properties": {
                "object_present": {"type": "boolean", "description": "true if what the job needs is on the table"},
                "reason": {"type": "string", "description": "a few words on what you see"},
            },
            "required": ["object_present", "reason"],
        },
        "expects_response": True,
        "response_timeout_secs": 5,
        "pre_tool_speech": "off",
    },
    {
        "name": "report_result",
        "description": "Record your verdict after looking at the before/after camera photo of a finished job. "
                       "Call it before saying your success or failure line.",
        "parameters": {
            "type": "object",
            "properties": {
                "success": {"type": "boolean", "description": "true if the photo shows the job succeeded"},
                "reason": {"type": "string", "description": "a few words on what you see in the photo"},
            },
            "required": ["success", "reason"],
        },
        "expects_response": True,
        "response_timeout_secs": 5,
        "pre_tool_speech": "off",
    },
]


def main() -> None:
    from elevenlabs.client import ElevenLabs

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Jingle - pulp_friction packing elf")
    ap.add_argument("--llm", default="gemini-2.5-flash", help="fast LLM keeps latency low")
    ap.add_argument("--tts", default=None,
                    help="default: eleven_flash_v2 for English (required by ElevenLabs), eleven_flash_v2_5 otherwise")
    ap.add_argument("--voice-id", default=os.environ.get("ELEVENLABS_VOICE_ID"),
                    help="voice from your ElevenLabs voice library (default: the platform default voice)")
    ap.add_argument("--new", action="store_true", help="create a new agent even if one was created before")
    args = ap.parse_args()

    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        sys.exit("ELEVENLABS_API_KEY is missing: add it to laptop/.env yourself")
    client = ElevenLabs(api_key=api_key)
    ids = {} if args.new or not IDS_FILE.exists() else json.loads(IDS_FILE.read_text())
    tool_ids: dict[str, str] = ids.get("tools", {})

    for spec in TOOLS:
        request = {"tool_config": {"type": "client", **spec}}
        if spec["name"] in tool_ids:
            client.conversational_ai.tools.update(tool_ids[spec["name"]], request=request)
            print(f"updated tool {spec['name']}")
        else:
            tool_ids[spec["name"]] = client.conversational_ai.tools.create(request=request).id
            print(f"created tool {spec['name']}: {tool_ids[spec['name']]}")

    IDS_FILE.write_text(json.dumps({**ids, "tools": tool_ids}, indent=2) + "\n")  # keep tool ids even if the agent call fails
    language = os.environ.get("LANGUAGE", "en")
    args.tts = args.tts or ("eleven_flash_v2" if language == "en" else "eleven_flash_v2_5")
    tts: dict = {"model_id": args.tts}
    if args.voice_id:
        tts["voice_id"] = args.voice_id
    if args.tts == "eleven_v3_conversational":
        tts["expressive_mode"] = True
    conversation_config = {
        "agent": {
            "first_message": "Ho ho hello! I'm Jingle, Santa's packing elf. Want me to pack the snowman?",
            "language": language,
            "prompt": {
                "prompt": (HERE / "voice_prompt.md").read_text(),
                "llm": args.llm,
                "temperature": 0.6,
                "tool_ids": list(tool_ids.values()),
                # built-in: stay silent when people are talking to each other, not to Jingle
                "built_in_tools": {"skip_turn": {"name": "skip_turn", "description": "", "params": {"system_tool_type": "skip_turn"}}},
            },
        },
        "tts": tts,
        "turn": {"turn_eagerness": "eager"},
        "conversation": {"file_input": {"enabled": True, "max_files_per_conversation": 50}},  # camera photos  # answer fast; short commands like "stop!" end the turn quickly
    }

    if ids.get("agent_id"):
        client.conversational_ai.agents.update(ids["agent_id"], conversation_config=conversation_config,
                                               name=args.name)
        agent_id = ids["agent_id"]
        print(f"updated agent {agent_id}")
    else:
        agent_id = client.conversational_ai.agents.create(conversation_config=conversation_config,
                                                          name=args.name, tags=["pulp_friction"]).agent_id
        print(f"created agent {agent_id}")

    IDS_FILE.write_text(json.dumps({"agent_id": agent_id, "tools": tool_ids}, indent=2) + "\n")
    env_text = ENV_FILE.read_text() if ENV_FILE.exists() else ""
    if f"ELEVENLABS_AGENT_ID={agent_id}" not in env_text:
        lines = [l for l in env_text.splitlines() if not l.startswith("ELEVENLABS_AGENT_ID=")]
        lines.append(f"ELEVENLABS_AGENT_ID={agent_id}")
        ENV_FILE.write_text("\n".join(lines) + "\n")
        print("wrote ELEVENLABS_AGENT_ID to .env")
    print(f"done. Open it at https://elevenlabs.io/app/agents/agents/{agent_id}")


if __name__ == "__main__":
    load_env(ENV_FILE)
    main()
