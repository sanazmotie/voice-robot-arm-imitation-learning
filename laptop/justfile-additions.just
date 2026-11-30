# Recipes we added to the laptop/justfile of the official hackathon repo
# (https://github.com/mosaico-labs/hackathon-physical-education-vol1).
# Paste them into that justfile: they use its `_robot`, `_teleop`, `_cams` and `_repo` variables.
# Copy robot_tools/*.py into laptop/tools/ first.

# run a trained policy on the arm, optional fps (default 30): lower = the arm moves slower
rollout run task fps="30":
    uv run lerobot-rollout --strategy.type=base {{ _robot }} {{ _cams }} \
        --policy.path="{{ run }}/checkpoints/last/pretrained_model" --task={{ quote(task) }} --fps={{ fps }}

# DAgger: the policy runs; space = pause it (leader moves to the follower's pose), tab = start/stop recording your
# correction with the leader, space = let the policy continue, Esc = quit. Only corrections are saved, one episode each,
# into data/<name> (name must start with rollout_). Do NOT press Enter (it tries to upload to the hub).
dagger run task name="rollout_task1_dagger" episodes="20" fps="30":
    uv run lerobot-rollout --strategy.type=dagger {{ _robot }} {{ _teleop }} {{ _cams }} \
        --policy.path="{{ run }}/checkpoints/last/pretrained_model" --task={{ quote(task) }} --fps={{ fps }} \
        {{ _repo }}{{ name }} --dataset.root="data/{{ name }}" --dataset.single_task={{ quote(task) }} \
        --dataset.num_episodes={{ episodes }} --dataset.video=false --dataset.push_to_hub=false --dataset.no_stamp=true

# same as rollout, plus miss recovery: if the gripper closes on nothing it backs off and retries (tools/rollout_recover.py)
rollout-recover run task fps="30":
    uv run python tools/rollout_recover.py --strategy.type=base {{ _robot }} {{ _cams }} \
        --policy.path="{{ run }}/checkpoints/last/pretrained_model" --task={{ quote(task) }} --fps={{ fps }}

# like dagger, but the leader arm follows the follower the whole time the policy runs (tools/rollout_mirror.py)
mirror run task name="rollout_mirror" episodes="20" fps="30":
    uv run python tools/rollout_mirror.py --strategy.type=dagger {{ _robot }} {{ _teleop }} {{ _cams }} \
        --policy.path="{{ run }}/checkpoints/last/pretrained_model" --task={{ quote(task) }} --fps={{ fps }} \
        {{ _repo }}{{ name }} --dataset.root="data/{{ name }}" --dataset.single_task={{ quote(task) }} \
        --dataset.num_episodes={{ episodes }} --dataset.video=false --dataset.push_to_hub=false --dataset.no_stamp=true
