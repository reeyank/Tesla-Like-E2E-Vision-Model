"""Step 3b: regroup shrunken moments by drive ("segment"), in time order.

Waymo shuffles moments across files, so one drive's moments are scattered
across many shards. The model's short-term memory needs a drive's consecutive
moments together, so we gather them here.

Output: <out>/segments/<split>/<segment>.pkl  -> list of moments sorted by time
        <out>/segments/<split>/index.json    -> {segment: number of moments}

    python regroup.py --split val --out ~/shrunk
"""
import argparse
import collections
import glob
import json
import os
import pickle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--out", default=os.path.expanduser("~/shrunk"))
    a = p.parse_args()

    by_seg = collections.defaultdict(list)
    files = sorted(glob.glob(os.path.join(a.out, a.split, "*.pkl")))
    for i, path in enumerate(files):
        with open(path, "rb") as f:
            for m in pickle.load(f):
                by_seg[m["segment"]].append(m)
        if (i + 1) % 25 == 0:
            print(f"read {i + 1}/{len(files)} shard files", flush=True)

    dst = os.path.join(a.out, "segments", a.split)
    os.makedirs(dst, exist_ok=True)
    index = {}
    for seg, moments in by_seg.items():
        moments.sort(key=lambda m: m["index"])
        with open(os.path.join(dst, seg + ".pkl"), "wb") as f:
            pickle.dump(moments, f, protocol=5)
        index[seg] = len(moments)
    with open(os.path.join(dst, "index.json"), "w") as f:
        json.dump(index, f)
    n = sum(index.values())
    print(f"DONE {a.split}: {len(index)} drives, {n} moments, "
          f"avg {n / max(len(index), 1):.1f} moments per drive -> {dst}")


if __name__ == "__main__":
    main()
