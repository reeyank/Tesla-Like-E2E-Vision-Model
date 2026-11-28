"""Step 4a: turn the shrunken drives into training examples.

One example = one moment of one drive:
    photos    8 cameras x 3 moments (now, 0.5 s ago, 1.0 s ago)   -> the model's eyes + memory
    calib     where each camera sits and points                     -> for the map builder
    ego       the car's last 4 s (position, speed, acceleration)    -> "how was I moving"
    intent    the route: 0 unknown, 1 straight, 2 left, 3 right
    future    where the car actually went in the next 5 s (20 points) -> the answer to learn
    rated     up to 3 expert-rated paths with scores 0-10 (validation only) -> for the score

Coordinates: meters, car at (0, 0) now, +x = forward, +y = left.
"""
import functools
import io
import json
import os
import pickle

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CAMS = (1, 2, 3, 4, 5, 6, 7, 8)  # FRONT, FRONT_LEFT, FRONT_RIGHT, SIDE_L, SIDE_R, REAR_L, REAR, REAR_R
IMG_W, IMG_H = 256, 288          # every photo is 256 wide; shorter ones are padded at the bottom to 288
MEM_BACK = (5, 10)               # memory = moments 5 and 10 frames back (10 Hz) = 0.5 s and 1.0 s ago
PAST_ROW = {5: -3, 10: -5}       # the same times as rows in the 4 Hz 'past' array (last row = now)
N_FUT = 20                       # 5 s at 4 Hz
N_RATED = 3
EGO_COLS = [0, 1, 3, 4, 5, 6]    # pos_x, pos_y, vel_x, vel_y, accel_x, accel_y (pos_z is always empty)


def is_rated(m):
    return any(s >= 0 for _, s in m["expert_paths"])


@functools.lru_cache(maxsize=4)
def load_drive(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def drive_meta(root, split, drives=None):
    """{drive: [[moment index, rated?], ...]}, cached in <root>/<split>/meta.json.

    Building it means reading each drive once, so we only do the drives we're asked for.
    """
    path = os.path.join(root, split, "meta.json")
    meta = json.load(open(path)) if os.path.exists(path) else {}
    if drives is None:
        drives = sorted(json.load(open(os.path.join(root, split, "index.json"))))
    missing = [d for d in drives if d not in meta]
    for i, d in enumerate(missing):
        with open(os.path.join(root, split, d + ".pkl"), "rb") as f:
            meta[d] = [[m["index"], int(is_rated(m))] for m in pickle.load(f)]
        if (i + 1) % 100 == 0:
            print(f"  indexing {split}: {i + 1}/{len(missing)} drives", flush=True)
    if missing:
        with open(path + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(path + ".tmp", path)
    return {d: meta[d] for d in drives}


def all_drives(root, split):
    return sorted(json.load(open(os.path.join(root, split, "index.json"))))


def _photo(jpeg):
    """JPEG -> (3, IMG_H, IMG_W) uint8, padded at the bottom; plus the real height."""
    a = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    h = a.shape[0]
    out = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    out[:min(h, IMG_H)] = a[:IMG_H]
    return torch.from_numpy(out).permute(2, 0, 1), h


def _pad_paths(paths, scores):
    """Waymo's rule: keep 3 rated paths x 20 points; pad by repeating the last one."""
    paths = [np.nan_to_num(p[:, :2]) for p in paths][:N_RATED]
    scores = list(scores)[:N_RATED]
    while len(paths) < N_RATED:
        paths.append(paths[-1])
        scores.append(scores[-1])
    fixed = []
    for p in paths:
        p = p[:N_FUT]
        if len(p) < N_FUT:
            p = np.concatenate([p, np.repeat(p[-1:], N_FUT - len(p), 0)])
        fixed.append(p)
    return np.stack(fixed).astype(np.float32), np.asarray(scores, np.float32)


class DriveDataset(Dataset):
    """Examples from a list of drives.

    training: every stored moment (2 per second, plus any rated ones).
    val:      every 5th moment (2 per second, like training) plus every rated moment.
    """

    def __init__(self, root, split, drives=None, images=True, val_every=5):
        self.root, self.split, self.images = root, split, images
        meta = drive_meta(root, split, drives)
        self.items, self.n_rated = [], 0
        for d in sorted(meta):
            for pos, (idx, rated) in enumerate(meta[d]):
                if split == "training" or idx % val_every == 0 or rated:
                    self.items.append((d, pos))
                    self.n_rated += rated

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        drive, pos = self.items[i]
        moments = load_drive(os.path.join(self.root, self.split, drive + ".pkl"))
        m = moments[pos]
        past = np.nan_to_num(m["past"])

        out = {
            "ego": torch.from_numpy(past[:, EGO_COLS].copy()),
            "intent": torch.tensor(m["intent"]),
            "future": torch.from_numpy(np.nan_to_num(m["future"][:N_FUT, :2]).copy()),
            "init_speed": torch.tensor(float(np.hypot(past[-1, 3], past[-1, 4]))),
        }
        # where the car was 0.5 s and 1.0 s ago, seen from now: (x, y, heading)
        pose = []
        for b in MEM_BACK:
            r = past[PAST_ROW[b]]
            heading = np.arctan2(r[4], r[3]) if np.hypot(r[3], r[4]) > 0.5 else 0.0
            pose.append([r[0], r[1], heading])
        out["mem_pose"] = torch.tensor(pose, dtype=torch.float32)

        rated = is_rated(m)
        if rated:
            paths, scores = _pad_paths(*zip(*m["expert_paths"]))
        else:
            paths, scores = np.zeros((N_RATED, N_FUT, 2), np.float32), -np.ones(N_RATED, np.float32)
        out["rated_paths"], out["rated_scores"] = torch.from_numpy(paths), torch.from_numpy(scores)
        out["has_rated"] = torch.tensor(rated)

        if self.images:
            by_index = {x["index"]: x for x in moments}
            frames = [m] + [by_index.get(m["index"] - b) for b in MEM_BACK]
            n = len(frames)
            imgs = torch.zeros(n, len(CAMS), 3, IMG_H, IMG_W, dtype=torch.uint8)
            heights = torch.zeros(n, len(CAMS), dtype=torch.long)
            intr = torch.ones(n, len(CAMS), 4)
            extr = torch.eye(4).repeat(n, len(CAMS), 1, 1)
            ok = torch.zeros(n, dtype=torch.bool)
            for f, fr in enumerate(frames):
                if fr is None:
                    continue
                ok[f] = True
                for c, cam in enumerate(CAMS):
                    imgs[f, c], heights[f, c] = _photo(fr["cams"][cam])
                    intr[f, c] = torch.from_numpy(fr["calib"][cam]["intrinsic"][:4].astype(np.float32))
                    extr[f, c] = torch.from_numpy(fr["calib"][cam]["extrinsic"].astype(np.float32))
            out.update(images=imgs, heights=heights, intr=intr, extr=extr, frame_ok=ok)
        return out
