"""Step 4c: score a model (or a simple baseline) on validation drives.

Scores:
    ADE      average distance (m) between our chosen path and where the car really went
    FDE      distance (m) at the 5 s mark
    minADE   ADE of the best of the 6 candidates (would the right answer have been on our list?)
    RFS      Waymo's Rater Feedback Score, 0-10, on moments that experts rated. This is the
             challenge's main score. Uses the official formula (copied below).

    python waymo/evaluate.py --baseline const_vel --val-drives 100
    python waymo/evaluate.py --ckpt checkpoints/waymo/run.pt --val-drives 100
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import N_FUT, DriveDataset, all_drives  # noqa: E402


# ---- Waymo's Rater Feedback Score ------------------------------------------------------------
# Condensed from waymo_open_dataset/metrics/python/rater_feedback_utils.py (Apache 2.0),
# same math. A path scores the rating of the expert path it stays near (a "trust region" that
# is 1 m sideways x 4 m along at 3 s, 1.8 x 7.2 m at 5 s, half that when slow); outside it the
# score decays by 10x per threshold-width, but never below 4.
def rater_feedback_score(paths, probs, rated_paths, rated_scores, init_speed):
    """paths (B, I, 20, 2), probs (B, I), rated_paths (B, 3, 20, 2), rated_scores (B, 3), init_speed (B)"""
    padded = np.pad(rated_paths, ((0, 0), (0, 0), (1, 0), (0, 0)))
    lng = padded[..., 1:, :] - padded[..., :-1, :]
    mag = np.linalg.norm(lng, axis=-1)
    lng[..., 0, 0] = np.where(mag[..., 0] == 0, 1, lng[..., 0, 0])
    lng[..., 0, 1] = np.where(mag[..., 0] == 0, 0, lng[..., 0, 1])
    for t in range(1, lng.shape[2]):  # when the expert stands still, keep the last heading
        lng[..., t, :] = np.where(mag[..., t, None] == 0, lng[..., t - 1, :], lng[..., t, :])
    lat = np.stack([-lng[..., 1], lng[..., 0]], -1)
    lng = lng / np.linalg.norm(lng, axis=-1, keepdims=True)
    lat = lat / np.linalg.norm(lat, axis=-1, keepdims=True)

    diff = paths[:, None] - rated_paths[:, :, None]                    # (B, P, I, T, 2)
    t_idx = np.array([3, 5]) * 4 - 1
    lng_d = np.abs((lng[:, :, None] * diff).sum(-1))[..., t_idx]     # (B, P, I, 2)
    lat_d = np.abs((lat[:, :, None] * diff).sum(-1))[..., t_idx]
    scale = np.clip(0.5 + 0.5 * (init_speed - 1.4) / (11 - 1.4), 0.5, 1.0)[:, None]
    base = np.array([1.0, 1.8])
    lat_th, lng_th = scale * base * 1.0, scale * base * 4.0             # (B, 2)
    nd = np.maximum(lng_d / lng_th[:, None, None], lat_d / lat_th[:, None, None])
    inside = np.any(np.all(nd <= 1.0, axis=3), axis=1)                 # (B, I)
    per_axis = rated_scores[..., None, None] * 0.1 ** np.maximum(nd - 1.0, 0.0)
    per_path = per_axis.max(1).mean(-1)                                # (B, I)
    per_path = np.where(inside, per_path, np.maximum(4.0, per_path))
    return (per_path * probs).sum(-1)                                  # (B,)


# ---- baselines -------------------------------------------------------------------------------
def const_vel(batch):
    """Keep driving at the current speed and direction."""
    v = batch["ego"][:, -1, 2:4]  # vel_x, vel_y now
    t = torch.arange(1, N_FUT + 1) * 0.25
    path = v[:, None] * t[None, :, None]
    return path[:, None], torch.zeros(len(v), 1)


def ground_truth(batch):
    """What the human actually did (a reference ceiling for RFS)."""
    return batch["future"][:, None], torch.zeros(len(batch["future"]), 1)


# ---- scoring loop ----------------------------------------------------------------------------
class Scorer:
    def __init__(self):
        self.ade, self.fde, self.min_ade, self.rfs = [], [], [], []
        self.ade3_top, self.ade5_top = [], []  # Waymo leaderboard ADE: vs the top-rated expert path

    def add(self, paths, scores, batch):
        """paths (B, I, 20, 2), scores (B, I) on CPU."""
        fut = batch["future"]
        err = (paths - fut[:, None]).norm(dim=-1)                   # (B, I, 20)
        pick = scores.argmax(1)
        chosen = err[torch.arange(len(err)), pick]                   # (B, 20)
        self.ade += chosen.mean(1).tolist()
        self.fde += chosen[:, -1].tolist()
        self.min_ade += err.mean(2).min(1).values.tolist()
        r = batch["has_rated"]
        if r.any():
            best = paths[torch.arange(len(paths)), pick][:, None]   # submit our top choice only
            top = batch["rated_paths"][r][torch.arange(int(r.sum())), batch["rated_scores"][r].argmax(1)]
            d = (best[r][:, 0] - top).norm(dim=-1)                  # (n, 20)
            self.ade3_top += d[:, :12].mean(1).tolist()
            self.ade5_top += d.mean(1).tolist()
            self.rfs += rater_feedback_score(
                best[r].double().numpy(), np.ones((int(r.sum()), 1)),
                batch["rated_paths"][r].double().numpy(), batch["rated_scores"][r].double().numpy(),
                batch["init_speed"][r].double().numpy()).tolist()

    def summary(self):
        f = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
        return {"ADE": f(self.ade), "FDE": f(self.fde), "minADE": f(self.min_ade),
                "RFS": f(self.rfs), "n": len(self.ade), "n_rated": len(self.rfs),
                "ADE3_top": f(self.ade3_top), "ADE5_top": f(self.ade5_top)}


def to_device(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, dev, amp=False):
    model.eval()
    s = Scorer()
    for batch in loader:
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            paths, scores = model(to_device(batch, dev))
        s.add(paths.float().cpu(), scores.float().cpu(), batch)
    model.train()
    return s.summary()


def fmt(m):
    return (f"ADE {m['ADE']:.2f} m | FDE {m['FDE']:.2f} m | minADE {m['minADE']:.2f} m | "
            f"RFS {m['RFS']:.2f} ({m['n_rated']} rated) | {m['n']} moments | "
            f"leaderboard ADE@3s {m['ADE3_top']:.2f} m, ADE@5s {m['ADE5_top']:.2f} m")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/waymo/segments")
    p.add_argument("--ckpt")
    p.add_argument("--baseline", choices=["const_vel", "ground_truth"])
    p.add_argument("--val-drives", type=int, default=0, help="0 = all 479")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    drives = all_drives(a.data, "val")
    drives = drives[:a.val_drives] if a.val_drives else drives
    if a.baseline:
        ds = DriveDataset(a.data, "val", drives, images=False)
        loader = torch.utils.data.DataLoader(ds, a.bs, num_workers=a.workers)
        s, fn = Scorer(), {"const_vel": const_vel, "ground_truth": ground_truth}[a.baseline]
        for batch in loader:
            s.add(*fn(batch), batch)
        print(f"{a.baseline}: {fmt(s.summary())}")
        return

    from model import Driver
    from train import pick_device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    dev = pick_device()
    model = Driver(blind=ck["args"]["blind"], pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    ds = DriveDataset(a.data, "val", drives, images=not ck["args"]["blind"])
    loader = torch.utils.data.DataLoader(ds, a.bs, num_workers=a.workers)
    print(f"{a.ckpt}: {fmt(evaluate(model, loader, dev, amp=dev.type == 'cuda'))}")


if __name__ == "__main__":
    main()
