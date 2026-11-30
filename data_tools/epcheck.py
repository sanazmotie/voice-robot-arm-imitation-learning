import sys, pyarrow as pa, pyarrow.parquet as pq, glob, numpy as np
d = sys.argv[1]
fs = sorted(glob.glob(f"{d}/data/**/*.parquet", recursive=True))
t = pa.concat_tables([pq.read_table(f, columns=["episode_index","timestamp","action"]) for f in fs])
ep = np.array(t["episode_index"]); ts = np.array(t["timestamp"]); a = np.stack(t["action"].to_numpy(zero_copy_only=False))
for e in np.unique(ep):
    m = ep==e; act=a[m]; tt=ts[m]
    sp = np.abs(np.diff(act,axis=0)).sum(1); mv = np.where(sp>0.5)[0]
    g = act[:,5]; closes = int((np.diff((g<15).astype(int))==1).sum())
    if not len(mv): print(f"ep {e}: {tt[-1]:.0f}s  NO MOTION"); continue
    tail = tt[-1]-tt[mv[-1]]
    print(f"ep {e}: {tt[-1]:4.0f}s | active {tt[mv[0]]:3.0f}-{tt[mv[-1]]:3.0f}s | idle at end {tail:3.0f}s | gripper closes {closes}")
