"""Step 1: collect a dataset of expert demonstrations.

Each sample = (camera image, instruction tokens, expert action at that moment).

Key trick (DART-style noise injection): on half the episodes we *execute* a
noisy version of the expert's action but *record* the clean expert action.
That puts the robot in slightly-off states and shows the model how to
recover. Without it, small mistakes at test time compound (covariate shift)
because the model has never seen an off-course state.
"""
import argparse
import os
import time

import numpy as np

from world import World, tokenize


def collect(n_episodes, seed, noisy_frac=0.5):
    world = World(seed)
    rng = np.random.default_rng(seed + 1)
    obs, actions, ep_ids, tokens = [], [], [], []
    successes = 0
    for ep in range(n_episodes):
        o = world.reset()
        tokens.append(tokenize(world.instruction))
        noisy = rng.random() < noisy_frac
        n = np.zeros(2)
        done = False
        while not done:
            a = world.expert_action()
            obs.append(o)
            actions.append(a)
            ep_ids.append(ep)
            if noisy:  # temporally-correlated noise so we drift off course for a while
                n = 0.85 * n + rng.normal(0, [0.25, 0.1])
            o, done, info = world.step(a + n)
        successes += info["success"]
    return dict(obs=np.stack(obs), actions=np.stack(actions),
                ep_ids=np.array(ep_ids, np.int32), tokens=np.stack(tokens)), successes / n_episodes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/train.npz")
    args = p.parse_args()

    t0 = time.time()
    data, sr = collect(args.episodes, args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **data)
    print(f"{args.episodes} episodes, {len(data['obs'])} frames, "
          f"expert success {sr:.1%} (incl. noisy episodes), {time.time() - t0:.0f}s -> {args.out}")
