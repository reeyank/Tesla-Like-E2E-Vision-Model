"""Step 4: closed-loop evaluation. The model actually drives.

Low validation loss is necessary but not sufficient. The real test is letting
the model control the robot in new scenes it has never seen, where its own
small errors feed back into what it sees next.

We also run an ablation that blanks the instruction. If the model truly uses
language, success should drop to about chance (~25% with 4 landmarks).
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from model import TinyVLA, preprocess
from world import IMG, MAX_TOKENS, World, tokenize


def load(path, dev):
    ck = torch.load(path, map_location=dev)
    m = TinyVLA(len(ck["vocab"]), img=IMG, max_tokens=MAX_TOKENS, chunk=ck["chunk"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def policy_action(model, obs, tokens, dev):
    o = torch.from_numpy(obs[None]).to(dev)
    t = torch.from_numpy(tokens[None]).to(dev)
    return model(preprocess(o), t)[0, 0].cpu().numpy()  # execute first action of the chunk


def rollout(world, model, dev, target=None, blank=False, record=False):
    obs = world.reset(target)
    tokens = np.zeros(MAX_TOKENS, np.int64) if blank else tokenize(world.instruction)
    frames, done = [], False
    while not done:
        if record:
            frames.append(obs)
        a = world.expert_action() if model is None else policy_action(model, obs, tokens, dev)
        obs, done, info = world.step(a)
    if record:
        frames.append(obs)
    return info, frames


def frame_to_pil(obs, text, status, color):
    big = Image.fromarray(obs).resize((256, 256), Image.NEAREST)
    canvas = Image.new("RGB", (256, 300), (20, 20, 24))
    canvas.paste(big, (0, 44))
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), f'"{text}"', fill=(240, 240, 240))
    d.text((8, 24), status, fill=color)
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/tinyvla.pt")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--gif", default="outputs/rollouts.gif")
    args = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load(args.ckpt, dev)

    seed = 10_000  # unseen scenes (training used seed 0)
    for name, m, blank in [("expert", None, False), ("TinyVLA", model, False),
                           ("TinyVLA, instruction blanked", model, True)]:
        world = World(seed)
        res = [rollout(world, m, dev, blank=blank)[0] for _ in range(args.episodes)]
        s = np.mean([r["success"] for r in res])
        w = np.mean([r["wrong"] for r in res])
        to = np.mean([r["timeout"] for r in res])
        print(f"{name:30s} success {s:6.1%}   wrong landmark {w:6.1%}   timeout {to:6.1%}")

    # Language-grounding demo: same scene, a different instruction each time.
    pil = []
    for scene in range(3):
        for target in range(4):
            world = World(seed + 500 + scene)
            info, frames = rollout(world, model, dev, target=target, record=True)
            ok = info["success"]
            for i, f in enumerate(frames):
                last = i == len(frames) - 1
                status = (("ARRIVED" if ok else "FAILED") if last else f"step {i}")
                col = (120, 230, 120) if (last and ok) else (240, 110, 110) if last else (160, 160, 170)
                pil += [frame_to_pil(f, world.instruction, status, col)] * (8 if last else 1)
    os.makedirs(os.path.dirname(args.gif), exist_ok=True)
    pil[0].save(args.gif, save_all=True, append_images=pil[1:], duration=60, loop=0)
    print(f"saved demo -> {args.gif}")


if __name__ == "__main__":
    main()
