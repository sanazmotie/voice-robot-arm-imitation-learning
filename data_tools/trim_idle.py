"""Copy a LeRobot v3 dataset, dropping the motionless frames at the start of every episode.

    python trim_idle.py <src_root> <dst_root> [--keep 3] [--thresh 0.5]

An episode "starts" at the first frame where the summed absolute change of the action vector
exceeds --thresh; --keep frames before that are kept so the policy still sees the start pose.
Rows are cut directly in the parquet files (images are copied byte for byte, nothing is
re-encoded), then frame_index / timestamp / index and the episode metadata are renumbered.
Per-episode and global stats are left as they are (they barely change). The source is never modified.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--keep", type=int, default=3)
p.add_argument("--thresh", type=float, default=0.5)
a = p.parse_args()
src, dst = Path(a.src), Path(a.dst)
if dst.exists():
    raise SystemExit(f"{dst} already exists")
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("data"))

info = json.loads((src / "meta/info.json").read_text())
fps = info["fps"]

# 1) find the start frame of every episode and rewrite the data files
start_of, new_len = {}, {}
data_files = sorted((src / "data").rglob("*.parquet"))
next_index = 0
for f in data_files:
    t = pq.read_table(f)
    eps = t.column("episode_index").to_numpy()
    parts = []
    for ep in sorted(set(eps.tolist()), key=lambda e: np.where(eps == e)[0][0]):
        rows = np.where(eps == ep)[0]
        sub = t.take(pa.array(rows))
        act = np.stack(sub.column("action").to_numpy(zero_copy_only=False))
        speed = np.abs(np.diff(act, axis=0)).sum(1)
        moving = np.where(speed > a.thresh)[0]
        start = max(0, int(moving[0]) - a.keep) if len(moving) else 0
        sub = sub.slice(start)
        n = sub.num_rows
        def setcol(tb, name, arr):
            i = tb.schema.get_field_index(name)
            return tb.set_column(i, tb.schema.field(name), pa.array(arr, type=tb.schema.field(name).type))
        sub = setcol(sub, "frame_index", np.arange(n))
        sub = setcol(sub, "timestamp", (np.arange(n) / fps).astype(np.float32))
        sub = setcol(sub, "index", np.arange(next_index, next_index + n))
        next_index += n
        start_of[ep], new_len[ep] = start, n
        parts.append(sub)
    out = dst / f.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(parts), out)

# 2) episode metadata: lengths and global index ranges
for f in sorted((src / "meta/episodes").rglob("*.parquet")):
    t = pq.read_table(f)
    eps = t.column("episode_index").to_pylist()
    lengths = [new_len[e] for e in eps]
    # global ranges follow the order episodes appear in the data (ascending episode index)
    order = sorted(new_len)
    frm, acc = {}, 0
    for e in order:
        frm[e] = acc
        acc += new_len[e]
    for name, vals in [("length", lengths), ("dataset_from_index", [frm[e] for e in eps]),
                       ("dataset_to_index", [frm[e] + new_len[e] for e in eps])]:
        i = t.schema.get_field_index(name)
        t = t.set_column(i, t.schema.field(name), pa.array(vals, type=t.schema.field(name).type))
    pq.write_table(t, dst / f.relative_to(src))

# 3) totals
info["total_frames"] = int(sum(new_len.values()))
(dst / "meta/info.json").write_text(json.dumps(info, indent=4))

dropped = sum(start_of.values())
total = dropped + info["total_frames"]
for e in sorted(start_of):
    print(f"episode {e}: dropped {start_of[e]} frames ({start_of[e]/fps:.1f}s)")
print(f"done: {len(new_len)} episodes, dropped {dropped}/{total} frames ({100*dropped/max(total,1):.1f}%)")
