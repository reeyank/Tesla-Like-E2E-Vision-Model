"""Look inside one Waymo E2E file: count what's in it and draw one moment.

Usage (on the Lambda machine):  python inspect_shard.py <tfrecord> <out_dir>
"""
import collections
import io
import os
import struct
import sys

sys.path.insert(0, os.path.expanduser("~/work/pb"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e

CAM = {1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT", 4: "SIDE_LEFT",
       5: "SIDE_RIGHT", 6: "REAR_LEFT", 7: "REAR", 8: "REAR_RIGHT"}
INTENT = {0: "UNKNOWN", 1: "GO_STRAIGHT", 2: "GO_LEFT", 3: "GO_RIGHT"}
# where each camera goes in a 3x3 grid (center = bird's-eye plot)
GRID = {"FRONT_LEFT": 0, "FRONT": 1, "FRONT_RIGHT": 2, "SIDE_LEFT": 3, "SIDE_RIGHT": 5,
        "REAR_LEFT": 6, "REAR": 7, "REAR_RIGHT": 8}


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


def main(path, out):
    os.makedirs(out, exist_ok=True)
    per_seg = collections.Counter()
    intents = collections.Counter()
    n_rated = 0
    jpeg_bytes, sizes = [], set()
    example = None
    for raw in read_tfrecord(path):
        fr = e2e.E2EDFrame.FromString(raw)
        per_seg[fr.frame.context.name] += 1
        intents[INTENT[fr.intent]] += 1
        rated = len(fr.preference_trajectories) > 0
        n_rated += rated
        for im in fr.frame.images:
            jpeg_bytes.append(len(im.image))
        if example is None or (rated and not example[1]):
            example = (fr, rated)
    fr = example[0]
    for im in fr.frame.images:
        sizes.add((CAM[im.name], Image.open(io.BytesIO(im.image)).size))

    n = sum(per_seg.values())
    print(f"records (moments): {n}")
    print(f"segments: {len(per_seg)}   moments per segment: {sorted(set(per_seg.values()))}")
    print(f"cameras per moment: {len(fr.frame.images)}   avg JPEG {sum(jpeg_bytes) / len(jpeg_bytes) / 1e3:.0f} KB")
    print("camera resolutions:", sorted(sizes))
    print(f"route intents: {dict(intents)}")
    print(f"moments with expert-rated paths: {n_rated}")
    print(f"past path points: {len(fr.past_states.pos_x)}   future path points: {len(fr.future_states.pos_x)}")

    # ---- draw it ----
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    for im in fr.frame.images:
        ax = axes.flat[GRID[CAM[im.name]]]
        ax.imshow(Image.open(io.BytesIO(im.image)))
        ax.set_title(CAM[im.name], fontsize=9)
        ax.axis("off")
    ax = axes.flat[4]
    ax.plot(fr.past_states.pos_y, fr.past_states.pos_x, "o-", c="tab:blue", ms=3, label="past 4 s")
    ax.plot(fr.future_states.pos_y, fr.future_states.pos_x, "o-", c="tab:green", ms=3, label="actual future 5 s")
    for t in fr.preference_trajectories:
        ax.plot(t.pos_y, t.pos_x, "--", alpha=0.7, label=f"expert path, score {t.preference_score:.0f}/10")
    ax.plot(0, 0, "k^", ms=10)
    ax.invert_xaxis()  # +y is left, so flip to make left appear on the left
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(f"bird's-eye view (m)   route: {INTENT[fr.intent]}", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(f"segment {fr.frame.context.name[:16]}...", fontsize=10)
    plt.tight_layout()
    fig.savefig(f"{out}/moment.jpg", dpi=80)
    print(f"saved {out}/moment.jpg")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
