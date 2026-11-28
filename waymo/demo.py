"""Make a demo video: the trained model driving through validation drives it never saw.

Each frame shows the three front cameras (the model's chosen path drawn onto the road) and a
bird's-eye view with all 6 candidate paths, the one the picker chose, and where the human
actually drove. The model runs on every moment (10 per second), so the video plays in real time.

    uv run python waymo/demo.py --find                       # list drives with turns worth showing
    uv run python waymo/demo.py --drives <id> <id> --out outputs/waymo/demo.mp4 --gif docs/demo.gif
"""
import argparse
import os
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DriveDataset, all_drives, load_drive  # noqa: E402
from evaluate import to_device  # noqa: E402
from model import Driver  # noqa: E402
from train import pick_device  # noqa: E402

INTENT = {0: "unknown", 1: "go straight", 2: "turn left", 3: "turn right"}
SHOW = [1, 0, 2]  # FRONT_LEFT, FRONT, FRONT_RIGHT (indices into data.CAMS), left to right
BG, FG, DIM = "#0d1117", "#e6edf3", "#7d8590"
PICK, HUMAN, CAND = "#2ff3e0", "#ffb000", "#8b5cf6"


def find(root):
    """Drives where the route turns and the car really turns (big sideways motion)."""
    rows = []
    for d in all_drives(root, "val"):
        ms = load_drive(os.path.join(root, "val", d + ".pkl"))
        lat = max(abs(float(np.nan_to_num(m["future"][19, 1]))) for m in ms)
        speed = np.mean([np.hypot(*np.nan_to_num(m["past"][-1, 3:5])) for m in ms])
        intents = sorted({int(m["intent"]) for m in ms})
        rows.append((lat, speed, d, intents))
    for lat, speed, d, intents in sorted(rows, reverse=True)[:40]:
        print(f"{d}  max sideways {lat:5.1f} m  avg speed {speed:4.1f} m/s  intents {intents}")


def project(path, intr, extr):
    """Ground points (N, 2) in car coordinates -> pixels (N, 2) for one camera, NaN if behind it."""
    pts = np.c_[path, np.zeros(len(path))]
    cam = (pts - extr[:3, 3]) @ extr[:3, :3]          # car -> camera frame (x out of lens, y left, z up)
    fu, fv, cu, cv = intr
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.c_[cu - fu * cam[:, 1] / cam[:, 0], cv - fv * cam[:, 2] / cam[:, 0]]
    uv[cam[:, 0] < 1.0] = np.nan
    return uv


def draw(fig, b, paths, probs, pick, t, title):
    fig.clf()
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25], height_ratios=[1, 0.12],
                          left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.03, hspace=0.05)
    chosen = paths[pick]
    # cameras
    for k, c in enumerate(SHOW):
        ax = fig.add_subplot(gs[0, k])
        h = int(b["heights"][0, 0, c])
        ax.imshow(b["images"][0, 0, c].permute(1, 2, 0).numpy()[:h])
        for path, col, lw, ls in ((b["future"][0].numpy(), HUMAN, 1.6, (0, (3, 2))), (chosen, PICK, 2.6, "-")):
            uv = project(np.r_[[[0.5, 0]], path], b["intr"][0, 0, c].numpy(), b["extr"][0, 0, c].numpy())
            ax.plot(uv[:, 0], uv[:, 1], color=col, lw=lw, ls=ls, solid_capstyle="round")
        ax.set_xlim(0, 256)
        ax.set_ylim(h, 0)
        ax.axis("off")
    # bird's-eye view: forward is up, left is left
    ax = fig.add_subplot(gs[:, 3])
    ax.set_facecolor("#161b22")
    for r in (10, 20, 30, 40, 50):
        ax.axhline(r, color="#21262d", lw=0.8, zorder=0)
    past = b["ego"][0, :, :2].numpy()
    ax.plot(-past[:, 1], past[:, 0], color=DIM, lw=2, label="last 4 s")
    for i, (p, w) in enumerate(zip(paths, probs)):
        if i != pick:
            ax.plot(-p[:, 1], p[:, 0], color=CAND, lw=1.2, alpha=0.25 + 0.75 * w)
    ax.plot([], [], color=CAND, lw=1.2, label="other candidates")
    fut = b["future"][0].numpy()
    ax.plot(-fut[:, 1], fut[:, 0], color=HUMAN, lw=2, ls=(0, (3, 2)), label="human driver")
    ax.plot(-chosen[:, 1], chosen[:, 0], color=PICK, lw=3, label="model's choice")
    ax.scatter(-chosen[::4, 1], chosen[::4, 0], color=PICK, s=10, zorder=5)
    ax.add_patch(plt.Rectangle((-1, -2.5), 2, 4.8, color=FG, zorder=6))
    ax.set_xlim(-30, 30)
    ax.set_ylim(-12, 60)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#30363d")
    ax.legend(loc="lower left", fontsize=7.5, facecolor="#161b22", edgecolor="#30363d", labelcolor=FG)
    ax.text(0.98, 0.98, "bird's-eye view\n5 s plan, grid = 10 m", transform=ax.transAxes,
            ha="right", va="top", color=DIM, fontsize=7.5)
    # caption
    cap = fig.add_subplot(gs[1, :3])
    cap.axis("off")
    speed = float(b["init_speed"][0]) * 3.6
    cap.text(0, 0.5, f"route: {INTENT[int(b['intent'][0])]}    speed: {speed:4.0f} km/h    "
             f"plan: best of 6 candidates    t = {t:4.1f} s",
             color=FG, fontsize=10, va="center", family="monospace")
    fig.suptitle(title, color=FG, fontsize=12, x=0.01, ha="left", y=0.97, weight="bold")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/waymo/segments")
    p.add_argument("--ckpt", default="checkpoints/waymo/driver_ep15.pt")
    p.add_argument("--find", action="store_true")
    p.add_argument("--drives", nargs="+")
    p.add_argument("--every", type=int, default=1, help="use every Nth moment (1 = 10 fps real time)")
    p.add_argument("--out", default="outputs/waymo/demo.mp4")
    p.add_argument("--gif", help="also write a smaller GIF here (for the README)")
    p.add_argument("--gif-every", type=int, default=2)
    a = p.parse_args()
    if a.find:
        return find(a.data)

    dev = pick_device()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = Driver(blind=False, pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    tmp = tempfile.mkdtemp()
    fig = plt.figure(figsize=(12.8, 4.4), dpi=100)
    n = 0
    for k, d in enumerate(a.drives):
        ds = DriveDataset(a.data, "val", [d], images=True, val_every=a.every)
        loader = torch.utils.data.DataLoader(ds, 1, num_workers=4)
        for i, b in enumerate(loader):
            with torch.no_grad():
                paths, scores = model(to_device(b, dev))
            paths = paths[0].float().cpu().numpy()
            probs = torch.softmax(scores[0].float().cpu(), 0).numpy()
            draw(fig, b, paths, probs, int(probs.argmax()), i * 0.1 * a.every,
                 f"tinydriver-bev  ·  8 cameras in, 5-second plan out  ·  unseen Waymo drive {k + 1}")
            fig.savefig(os.path.join(tmp, f"{n:05d}.png"), facecolor=BG)
            n += 1
        print(f"drive {k + 1}/{len(a.drives)}: {len(ds)} frames", flush=True)

    fps = 10 / a.every
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "scale=1280:-2", a.out],
                   check=True)
    print(f"{n} frames -> {a.out}")
    if a.gif:
        vf = (f"select='not(mod(n\\,{a.gif_every}))',setpts=N/({fps / a.gif_every}*TB),scale=960:-1:flags=lanczos,"
              "split[x][y];[x]palettegen=max_colors=128[p];[y][p]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png",
                        "-vf", vf, a.gif], check=True)
        print(f"-> {a.gif} ({os.path.getsize(a.gif) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
