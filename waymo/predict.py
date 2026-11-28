"""Step 8: run a trained model on every moment of a split and save its chosen path for each.

    python waymo/predict.py --ckpt checkpoints/waymo/driver_ep15.pt --split test --out preds_test.npz

Output: npz with names (N,) and paths (N, 20, 2), in meters, car at (0, 0), +x forward, +y left.
Turn it into Waymo's submission file with make_submission.py.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DriveDataset, all_drives, load_drive  # noqa: E402
from evaluate import to_device  # noqa: E402
from model import Driver  # noqa: E402
from train import pick_device  # noqa: E402


class EveryMoment(DriveDataset):
    """Every stored moment (not just every 5th), plus its Waymo frame name."""

    def __init__(self, root, split, drives):
        super().__init__(root, split, drives, images=True, val_every=1)

    def __getitem__(self, i):
        out = super().__getitem__(i)
        drive, pos = self.items[i]
        out["row"] = torch.tensor(i)
        return out

    def name(self, i):
        drive, pos = self.items[i]
        return load_drive(os.path.join(self.root, self.split, drive + ".pkl"))[pos]["name"]


def main():
    torch.multiprocessing.set_sharing_strategy("file_system")  # many workers x many small tensors

    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/waymo/segments")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--drives", type=int, default=0, help="only the first N drives (testing)")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    dev = pick_device()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = Driver(blind=ck["args"]["blind"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    drives = all_drives(a.data, a.split)
    drives = drives[:a.drives] if a.drives else drives
    ds = EveryMoment(a.data, a.split, drives)
    loader = torch.utils.data.DataLoader(ds, a.bs, num_workers=a.workers)
    print(f"{a.split}: {len(ds)} moments from {len(drives)} drives, model {a.ckpt}", flush=True)

    rows, paths, t0 = [], [], time.time()
    with torch.no_grad():
        for k, batch in enumerate(loader):
            rows.append(batch.pop("row"))
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                cand, scores = model(to_device(batch, dev))
            cand, scores = cand.float().cpu(), scores.float().cpu()
            paths.append(cand[torch.arange(len(cand)), scores.argmax(1)])  # the picker's choice
            if k % 200 == 0:
                print(f"  {(k + 1) * a.bs}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
    rows = torch.cat(rows).numpy()
    paths = torch.cat(paths).numpy().astype(np.float32)
    names = np.array([ds.name(int(r)) for r in rows])
    assert len(set(names)) == len(names) == len(ds), "every moment exactly once"
    assert np.isfinite(paths).all()
    np.savez_compressed(a.out, names=names, paths=paths)
    print(f"saved {len(names)} predictions -> {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
