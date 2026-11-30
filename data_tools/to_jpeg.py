"""Copy a LeRobot dataset, re-encoding its embedded PNG images as JPEG (much smaller uploads).

    uv run python to_jpeg.py data/task1_single data/pick_snowman_jpg [quality]

Incremental: if the destination already exists, only data files that are new or changed since
the last run are converted; unchanged ones are kept, and files that no longer exist in the
source are removed from the destination. meta/ is always copied fresh. Whether a source file
is unchanged is decided by a fingerprint (size + hash of its first and last 1 MB) stored in
`<dst>.manifest.json` next to the destination (not inside it, so it is never uploaded).
Do not reuse the destination after an episode deletion has rewritten the source: the
fingerprints change, so those files are simply converted again (correct, just slower).

The copy keeps the same layout and schema; only the image bytes change (and the image file
names inside the parquet go from .png to .jpg, which is how Mosaico learns the format).
The source dataset is never modified.
"""

import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

args = [a for a in sys.argv[1:] if not a.startswith("--")]
# --trust-existing: a converted file with no manifest entry is assumed to match its source
# (use once after converting with the old, non-incremental version of this script)
trust_existing = "--trust-existing" in sys.argv
src, dst = Path(args[0]), Path(args[1])
quality = int(args[2]) if len(args) > 2 else 90
manifest_path = dst.parent / (dst.name + ".manifest.json")
manifest = json.loads(manifest_path.read_text()) if (dst.exists() and manifest_path.exists()) else {}
if manifest.get("_quality") not in (None, quality):
    manifest = {}  # different quality: convert everything again
manifest["_quality"] = quality

# everything except data/ is copied fresh each run (meta/ changes whenever episodes are added)
dst.mkdir(parents=True, exist_ok=True)
for item in src.iterdir():
    if item.name == "data":
        continue
    target = dst / item.name
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
    if item.is_dir():
        shutil.copytree(item, target)
    else:
        shutil.copy2(item, target)


def fingerprint(f: Path) -> str:
    size = f.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(f, "rb") as fh:
        h.update(fh.read(1 << 20))
        if size > 2 << 20:
            fh.seek(-(1 << 20), 2)
            h.update(fh.read(1 << 20))
    return h.hexdigest()


def to_jpeg(cell):
    if cell is None or not cell.get("bytes"):
        return cell
    img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    path = cell.get("path") or ""
    path = path.rsplit(".", 1)[0] + ".jpg" if path else path
    return {"bytes": buf.getvalue(), "path": path}


src_files = sorted((src / "data").rglob("*.parquet"))
wanted = {str(f.relative_to(src)) for f in src_files}

# drop converted files whose source no longer exists (e.g. after deleting episodes)
for old in sorted((dst / "data").rglob("*.parquet")) if (dst / "data").exists() else []:
    rel = str(old.relative_to(dst))
    if rel not in wanted:
        old.unlink()
        manifest.pop(rel, None)
        print(f"{rel}: removed (no longer in source)")

converted = skipped = 0
before = after = 0
for f in src_files:
    rel = str(f.relative_to(src))
    out = dst / rel
    fp = fingerprint(f)
    if out.exists() and (manifest.get(rel) == fp or (trust_existing and rel not in manifest)):
        manifest[rel] = fp
        skipped += 1
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    pf = pq.ParquetFile(f)
    schema = pf.schema_arrow
    image_cols = [n for n in schema.names if n.startswith("observation.images.")]
    writer = pq.ParquetWriter(tmp, schema)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        for c in image_cols:
            idx = t.schema.get_field_index(c)
            new = pa.array([to_jpeg(x) for x in t.column(c).to_pylist()], type=t.schema.field(c).type)
            t = t.set_column(idx, t.schema.field(c), new)
        writer.write_table(t)
    writer.close()
    tmp.replace(out)
    manifest[rel] = fp
    manifest_path.write_text(json.dumps(manifest, indent=1))  # saved after every file: safe to interrupt
    converted += 1
    before += f.stat().st_size
    after += out.stat().st_size
    print(f"{f.name}: {f.stat().st_size/1e9:.2f} GB -> {out.stat().st_size/1e9:.2f} GB", flush=True)

manifest_path.write_text(json.dumps(manifest, indent=1))
print(f"converted {converted} file(s), kept {skipped} unchanged"
      + (f"; converted {before/1e9:.1f} GB -> {after/1e9:.1f} GB ({before/max(after,1):.1f}x smaller)" if converted else ""))
