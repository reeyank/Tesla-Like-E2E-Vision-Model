"""Step 3a: download + shrink the Waymo E2E dataset, one file ("shard") at a time.

For every shard:
    download (2.6-3.7 GB) -> read each moment -> keep the ones we want
    -> resize the 8 camera photos to 256 px wide -> save small JPEGs + paths
    + route + camera calibration -> delete the big original.

Output: one small pickle per shard in <out>/<split>/. Run regroup.py afterwards to
gather moments by drive.

Re-running is safe: shards whose output already exists are skipped.

    python shrink.py --split val --out ~/shrunk --workers 24
    python shrink.py --split training --out ~/shrunk --workers 24
"""
import argparse
import io
import os
import pickle
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pb"))
from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e  # noqa: E402

BUCKET = "gs://waymo_open_dataset_end_to_end_camera_v_1_0_0"
PHOTO_WIDTH = 256
JPEG_QUALITY = 90
KEEP_EVERY = {"training": 5, "val": 1, "test": 1}  # 10 Hz -> 2 Hz for training
STATE_FIELDS = ("pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "accel_x", "accel_y")


def read_tfrecord(path):
    """TFRecord = [uint64 length][uint32 crc][data][uint32 crc], repeated."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            f.read(4)
            yield data


def states(s):
    """EgoTrajectoryStates -> (T, 7) float32 array in STATE_FIELDS order."""
    cols = [np.asarray(getattr(s, f), np.float32) for f in STATE_FIELDS]
    t = max(len(c) for c in cols)
    return np.stack([c if len(c) == t else np.full(t, np.nan, np.float32) for c in cols], 1)


def shrink_photo(jpeg_bytes):
    im = Image.open(io.BytesIO(jpeg_bytes))
    full_w = im.size[0]
    im.draft("RGB", (PHOTO_WIDTH, PHOTO_WIDTH))  # fast: decode at 1/2, 1/4... scale
    w, h = im.size
    new_h = round(h * PHOTO_WIDTH / w)
    im = im.convert("RGB").resize((PHOTO_WIDTH, new_h), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue(), PHOTO_WIDTH / full_w


def shrink_moment(fr):
    name = fr.frame.context.name
    seg, idx = name.rsplit("-", 1)
    cams, scale = {}, {}
    for im in fr.frame.images:
        cams[int(im.name)], scale[int(im.name)] = shrink_photo(im.image)
    calib = {}
    for c in fr.frame.context.camera_calibrations:
        intr = np.asarray(c.intrinsic, np.float64)
        s = scale.get(int(c.name), 1.0)
        intr[:4] *= s  # focal lengths + principal point scale with the photo
        calib[int(c.name)] = dict(
            intrinsic=intr.astype(np.float32),
            extrinsic=np.asarray(c.extrinsic.transform, np.float32).reshape(4, 4),
            width=round(c.width * s), height=round(c.height * s))
    return dict(
        name=name, segment=seg, index=int(idx), intent=int(fr.intent),
        past=states(fr.past_states), future=states(fr.future_states),
        expert_paths=[(states(t), float(t.preference_score)) for t in fr.preference_trajectories],
        cams=cams, calib=calib)


def process_file(path, split):
    keep_every = KEEP_EVERY[split]
    kept, seen = [], 0
    for raw in read_tfrecord(path):
        seen += 1
        fr = e2e.E2EDFrame.FromString(raw)
        idx = int(fr.frame.context.name.rsplit("-", 1)[1])
        rated = any(t.preference_score >= 0 for t in fr.preference_trajectories)
        if idx % keep_every == 0 or rated:
            kept.append(shrink_moment(fr))
    return kept, seen


def do_shard(shard_url, split, out_dir, tmp_dir):
    stem = shard_url.rsplit("/", 1)[1]
    out = os.path.join(out_dir, split, stem + ".pkl")
    if os.path.exists(out):
        return stem, "skipped", 0, 0, 0.0
    t0 = time.time()
    local = os.path.join(tmp_dir, stem)
    subprocess.run(["gcloud", "storage", "cp", "-q", shard_url, local], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        kept, seen = process_file(local, split)
    finally:
        os.remove(local)
    with open(out + ".tmp", "wb") as f:
        pickle.dump(kept, f, protocol=5)
    os.replace(out + ".tmp", out)  # only "done" once fully written
    return stem, "done", seen, len(kept), time.time() - t0


def list_shards(split):
    out = subprocess.run(["gcloud", "storage", "ls", f"{BUCKET}/{split}_*"],
                         check=True, capture_output=True, text=True).stdout
    return sorted(u for u in out.split() if ".tfrecord-" in u)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=list(KEEP_EVERY))
    p.add_argument("--out", default=os.path.expanduser("~/shrunk"))
    p.add_argument("--tmp", default=os.path.expanduser("~/raw"))
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--limit", type=int, default=0, help="only do the first N shards (for testing)")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, a.split), exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)

    shards = list_shards(a.split)
    if a.limit:
        shards = shards[:a.limit]
    print(f"{a.split}: {len(shards)} shards, {a.workers} workers", flush=True)
    t0, n_done, seen_tot, kept_tot = time.time(), 0, 0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(do_shard, s, a.split, a.out, a.tmp) for s in shards]
        for f in as_completed(futs):
            stem, status, seen, kept, secs = f.result()
            n_done += 1
            seen_tot += seen
            kept_tot += kept
            el = time.time() - t0
            eta = el / n_done * (len(shards) - n_done)
            print(f"[{n_done}/{len(shards)}] {status} {stem[-20:]} seen {seen} kept {kept} "
                  f"({secs:.0f}s)  elapsed {el / 60:.1f}m  eta {eta / 60:.1f}m", flush=True)
    print(f"DONE {a.split}: moments seen {seen_tot}, kept {kept_tot}, {(time.time() - t0) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
