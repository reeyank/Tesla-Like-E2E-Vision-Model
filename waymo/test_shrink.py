"""Step 2: test shrink.py + regroup.py on fake Waymo-shaped data (no download needed).

    uv run python waymo/test_shrink.py
"""
import io
import os
import pickle
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pb"))
import shrink  # noqa: E402
from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e  # noqa: E402

SIZES = {1: (972, 1079), 2: (972, 1079), 3: (972, 1079), 4: (972, 1079),
         5: (972, 1079), 6: (972, 587), 7: (972, 551), 8: (972, 587)}


def fake_jpeg(w, h, seed):
    arr = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def fake_frame(seg, idx, rated):
    fr = e2e.E2EDFrame()
    fr.frame.context.name = f"{seg}-{idx:03d}"
    for cam, (w, h) in SIZES.items():
        im = fr.frame.images.add()
        im.name = cam
        im.image = fake_jpeg(w, h, idx * 10 + cam)
        c = fr.frame.context.camera_calibrations.add()
        c.name, c.width, c.height = cam, w, h
        c.intrinsic.extend([1000.0, 1000.0, w / 2, h / 2, 0, 0, 0, 0, 0])
        c.extrinsic.transform.extend(np.eye(4).ravel().tolist())
    fr.intent = 2
    for field in shrink.STATE_FIELDS:
        getattr(fr.past_states, field).extend(np.arange(16, dtype=float) - 16)
        getattr(fr.future_states, field).extend(np.arange(20, dtype=float))
    for k in range(3):
        t = fr.preference_trajectories.add()
        t.pos_x.extend(np.arange(20, dtype=float))
        t.pos_y.extend(np.zeros(20))
        t.preference_score = 7.0 + k if rated else -1.0
    return fr.SerializeToString()


def write_tfrecord(path, records):
    with open(path, "wb") as f:
        for r in records:
            f.write(struct.pack("<Q", len(r)) + b"\0" * 4 + r + b"\0" * 4)


def main():
    tmp = tempfile.mkdtemp()
    # two drives, frames shuffled like Waymo; frame 7 of drive A is expert-rated
    recs = [fake_frame("A", i, rated=(i == 7)) for i in [12, 0, 7, 5, 3, 10]]
    recs += [fake_frame("B", i, rated=False) for i in [5, 1, 0]]
    shard = os.path.join(tmp, "training_x.tfrecord-00000-of-00001")
    write_tfrecord(shard, recs)

    kept, seen = shrink.process_file(shard, "training")
    names = sorted(m["name"] for m in kept)
    assert seen == 9, seen
    # training keeps every 5th frame (0, 5, 10) plus the rated frame 7
    assert names == ["A-000", "A-005", "A-007", "A-010", "B-000", "B-005"], names
    m = next(x for x in kept if x["name"] == "A-007")
    assert m["past"].shape == (16, 7) and m["future"].shape == (20, 7)
    assert [s for _, s in m["expert_paths"]] == [7.0, 8.0, 9.0]
    assert len(m["cams"]) == 8 and len(m["calib"]) == 8
    front = Image.open(io.BytesIO(m["cams"][1]))
    assert front.size == (256, 284), front.size
    assert m["calib"][1]["width"] == 256 and abs(m["calib"][1]["intrinsic"][0] - 1000 * 256 / 972) < 1e-3
    kb = sum(len(v) for v in m["cams"].values()) / 1e3
    print(f"ok: shrink keeps the right moments; 8 photos -> {kb:.0f} KB (noise images; real ones are smaller)")

    # regroup: write as if shrink.py produced it, then group by drive
    os.makedirs(os.path.join(tmp, "out", "training"))
    with open(os.path.join(tmp, "out", "training", "x.pkl"), "wb") as f:
        pickle.dump(kept, f)
    subprocess.run([sys.executable, os.path.join(HERE, "regroup.py"), "--split", "training",
                    "--out", os.path.join(tmp, "out")], check=True)
    with open(os.path.join(tmp, "out", "segments", "training", "A.pkl"), "rb") as f:
        a = pickle.load(f)
    assert [x["index"] for x in a] == [0, 5, 7, 10]
    print("ok: regroup puts each drive's moments together in time order")


if __name__ == "__main__":
    main()
