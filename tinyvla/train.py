"""Step 3: train the model from random weights with behavior cloning.

Behavior cloning is supervised learning on (observation, instruction) -> expert action.
The loss is the L1 distance between the predicted action chunk and the expert's
next K actions.
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from model import TinyVLA, preprocess
from world import IMG, MAX_TOKENS, VOCAB


def action_chunks(actions, ep_ids, k):
    """For each frame, the expert's next k actions (repeating the last one at episode end)."""
    n = len(actions)
    idx = np.arange(n)[:, None] + np.arange(k)[None]
    idx = np.minimum(idx, n - 1)
    # don't run past the end of this episode
    same = ep_ids[idx] == ep_ids[:, None]
    last = np.maximum.accumulate(np.where(same, idx, 0), axis=1)
    return actions[last]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.npz")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--out", default="checkpoints/tinyvla.pt")
    args = p.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    d = np.load(args.data)
    obs, actions, ep_ids, ep_tokens = d["obs"], d["actions"], d["ep_ids"], d["tokens"]
    chunks = action_chunks(actions, ep_ids, args.chunk)

    # hold out the last 5% of episodes for validation (split by episode, never by frame)
    n_ep = ep_ids.max() + 1
    is_val = ep_ids >= int(n_ep * 0.95)
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]

    # the whole dataset fits in unified memory, so keep it on the GPU
    obs_t = torch.from_numpy(obs).to(dev)
    tok_t = torch.from_numpy(ep_tokens[ep_ids]).to(dev)
    act_t = torch.from_numpy(chunks).to(dev)

    model = TinyVLA(len(VOCAB), img=IMG, max_tokens=MAX_TOKENS, chunk=args.chunk).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={dev}  params={n_params / 1e6:.2f}M  train frames={len(tr)}  val frames={len(va)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps_per_epoch = len(tr) // args.batch
    total, warmup = steps_per_epoch * args.epochs, 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))

    def loss_on(idx, train):
        idx = torch.from_numpy(idx).to(dev)
        pred = model(preprocess(obs_t[idx]), tok_t[idx])
        return (pred - act_t[idx]).abs().mean()

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(steps_per_epoch):
            loss = loss_on(perm[i * args.batch:(i + 1) * args.batch], True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            vl = np.mean([loss_on(va[i:i + 1024], False).item() for i in range(0, len(va), 1024)])
        print(f"epoch {epoch + 1:2d}/{args.epochs}  train L1 {tot / steps_per_epoch:.4f}  "
              f"val L1 {vl:.4f}  ({time.time() - t0:.0f}s)")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(), "chunk": args.chunk, "vocab": VOCAB}, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
