import sys, io, glob, os, numpy as np, pyarrow.parquet as pq, av
from PIL import Image
d, out, step = sys.argv[1], sys.argv[2], 4
os.makedirs(out, exist_ok=True)
html = ["<html><head><meta charset=utf-8><title>task1_pack episodes</title><style>body{font-family:-apple-system,sans-serif;background:#111;color:#eee;margin:20px}div.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px}figure{margin:0;background:#222;padding:8px;border-radius:8px}video{width:100%}figcaption{font-size:15px;padding:4px}</style></head><body><h2>task1_pack: every episode at 4x speed (left: front, right: wrist)</h2><div class=g>"]
for f in sorted(glob.glob(f"{d}/data/**/*.parquet", recursive=True)):
    pf = pq.ParquetFile(f)
    cur = None; c = None; s = None; n = 0
    def close():
        global c, s
        if c:
            for p in s.encode(): c.mux(p)
            c.close()
    for batch in pf.iter_batches(batch_size=256, columns=["episode_index","frame_index","observation.images.front","observation.images.wrist"]):
        b = batch.to_pydict()
        for ep, fi, fr, wr in zip(b["episode_index"], b["frame_index"], b["observation.images.front"], b["observation.images.wrist"]):
            if ep != cur:
                close(); cur = ep; n = 0
                path = f"{out}/ep{ep:02d}.mp4"
                c = av.open(path, "w"); s = c.add_stream("libx264", rate=30); s.width, s.height = 640, 240; s.pix_fmt = "yuv420p"
                html.append(f"<figure><video src='ep{ep:02d}.mp4' controls muted preload=metadata></video><figcaption><b>Episode {ep}</b></figcaption></figure>")
            if fi % step: continue
            a = Image.open(io.BytesIO(fr["bytes"])).resize((320,240)); w = Image.open(io.BytesIO(wr["bytes"])).resize((320,240))
            im = Image.new("RGB",(640,240)); im.paste(a,(0,0)); im.paste(w,(320,0))
            for p in s.encode(av.VideoFrame.from_image(im)): c.mux(p)
    close()
    print("done", f, flush=True)
html.append("</div></body></html>")
open(f"{out}/index.html","w").write("\n".join(html))
