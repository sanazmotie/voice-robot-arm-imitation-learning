#!/bin/bash
# trim -> jpeg -> check -> upload one recovery batch:  tools/fix_pipeline.sh cube_fix_one
set -e
N=$1; cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
while pgrep -f "[l]erobot-record" >/dev/null; do sleep 10; done
set -a; . ./.env 2>/dev/null; set +a; H=${CLOUD_HOST:-hackathon}
rm -rf "data/${N}_trim" "data/${N}_trim_jpg" "data/${N}_trim_jpg.manifest.json"
uv run python trim_idle.py "data/$N" "data/${N}_trim"
uv run python to_jpeg.py "data/${N}_trim" "data/${N}_trim_jpg"
echo "== before trim"; uv run python tools/epcheck.py "data/$N"
echo "== after trim";  uv run python tools/epcheck.py "data/${N}_trim_jpg"
rsync -az "data/${N}_trim_jpg/" "$H:hackathon-physical-education-vol1/cloud/data/$N/"
ssh $H "ls hackathon-physical-education-vol1/cloud/data/$N/data/chunk-000 | wc -l; python3 -c \"import json;i=json.load(open('hackathon-physical-education-vol1/cloud/data/$N/meta/info.json'));print('cloud:',i['total_episodes'],'eps',i['total_frames'],'frames')\""
echo UPLOAD_OK
