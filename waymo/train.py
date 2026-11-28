"""Step 4d: train the driving model (1 GPU, or several with torchrun).

    # free test on the Mac: can it memorize 2 drives?
    uv run python waymo/train.py --overfit 2 --steps 2000 --bs 4 --lr 5e-4

    # 4 GPUs: each GPU gets a different slice of every batch; after each step they average
    # what they learned ("data-parallel"), so all 4 copies of the model stay identical.
    torchrun --nproc_per_node 4 waymo/train.py --bs 32 --workers 28 --out checkpoints/waymo/driver.pt
    # baseline with no cameras
    torchrun --nproc_per_node 4 waymo/train.py --blind --epochs 10 --out checkpoints/waymo/blind.pt
    # last round: let the CNN's last block adjust too
    torchrun ... waymo/train.py --init checkpoints/waymo/driver.pt --unfreeze --epochs 3 --lr 1e-4 ...

--bs is per GPU; the real batch is bs x number of GPUs.
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DriveDataset, all_drives  # noqa: E402
from evaluate import evaluate, fmt, to_device  # noqa: E402
from model import Driver, driving_loss  # noqa: E402


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/waymo/segments")
    p.add_argument("--out", default="checkpoints/waymo/driver.pt")
    p.add_argument("--blind", action="store_true", help="no cameras (baseline)")
    p.add_argument("--unfreeze", action="store_true", help="also train the CNN's last block")
    p.add_argument("--init", help="start from this checkpoint's weights")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=0, help="stop after this many steps (0 = use epochs)")
    p.add_argument("--bs", type=int, default=32, help="per GPU")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--ego-drop", type=float, default=0.3, help="how often to hide the car's motion")
    p.add_argument("--workers", type=int, default=4, help="photo-unpacking processes per GPU")
    p.add_argument("--train-drives", type=int, default=0, help="0 = all 2037")
    p.add_argument("--val-drives", type=int, default=60)
    p.add_argument("--overfit", type=int, default=0, help="memorize test: train+score on N drives")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--price", type=float, default=1.99, help="$/hour, for the cost readout")
    p.add_argument("--device", help="force a device (e.g. cpu, for testing multi-process on a Mac)")
    a = p.parse_args()

    # ---- one process per GPU (torchrun sets these); plain `python` = 1 process ----
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(a.device) if a.device else pick_device()
    if dev.type == "cuda":
        dev = torch.device("cuda", local)
        torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo")
    main_proc = rank == 0
    log = print if main_proc else (lambda *x, **k: None)

    torch.manual_seed(0)
    amp = dev.type == "cuda"
    images = not a.blind

    # ---- data ----
    train_drives = all_drives(a.data, "training")
    if a.overfit:
        train_drives = train_drives[:a.overfit]
        a.ego_drop = 0.0
    elif a.train_drives:
        train_drives = train_drives[:a.train_drives]
    if main_proc:  # build the drive index once, before the other processes read it
        DriveDataset(a.data, "training", train_drives, images=False)
        if not a.overfit:
            DriveDataset(a.data, "val", all_drives(a.data, "val")[:a.val_drives], images=False)
    if world > 1:
        dist.barrier()
    train_ds = DriveDataset(a.data, "training", train_drives, images=images)
    val_ds = train_ds if a.overfit else DriveDataset(a.data, "val", all_drives(a.data, "val")[:a.val_drives],
                                                     images=images)
    sampler = torch.utils.data.DistributedSampler(train_ds, world, rank, shuffle=True, drop_last=True) \
        if world > 1 else None
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    if a.workers > 0:
        kw["prefetch_factor"] = 4
    train_dl = torch.utils.data.DataLoader(train_ds, a.bs, shuffle=sampler is None, sampler=sampler,
                                           drop_last=True, **kw)
    val_dl = torch.utils.data.DataLoader(val_ds, a.bs, **kw) if main_proc else None
    log(f"device {dev} x {world} | train {len(train_ds)} moments from {len(train_drives)} drives | "
        f"val {len(val_ds)} moments ({val_ds.n_rated} rated) | batch {a.bs} x {world} = {a.bs * world}",
        flush=True)

    # ---- model ----
    model = Driver(blind=a.blind, pretrained=images)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
    if a.unfreeze and images:
        model.eyes.unfreeze_last()
    model.to(dev).train()
    net = DDP(model, device_ids=[local] if dev.type == "cuda" else None) if world > 1 else model
    cnn = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("eyes.body")]
    rest = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("eyes.body")]
    opt = torch.optim.AdamW([{"params": rest}, {"params": cnn, "lr": a.lr * 0.1}], lr=a.lr, weight_decay=a.wd)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    n_train = sum(q.numel() for q in cnn + rest)
    n_all = sum(q.numel() for q in model.parameters())
    log(f"parameters: {n_train / 1e6:.1f}M trained, {(n_all - n_train) / 1e6:.1f}M frozen", flush=True)

    total = a.steps or a.epochs * len(train_dl)
    warm = min(500, total // 10)

    def lr_scale(step):  # warm up, then cosine down to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    # ---- loop ----
    if main_proc:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    step, t0, best_rfs = 0, time.time(), -1.0
    epoch = 0
    while step < total:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)
        run = {"loss": 0.0, "path_l1": 0.0, "pick": 0.0, "n": 0}
        for batch in train_dl:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_scale(step)
            batch = to_device(batch, dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                paths, scores = net(batch, ego_drop=a.ego_drop)
            loss, parts = driving_loss(paths.float(), scores.float(), batch["future"])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # with DDP, this is where the GPUs average their updates
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run["loss"] += loss.item()
            run["path_l1"] += parts["path_l1"]
            run["pick"] += parts["pick"]
            run["n"] += 1
            if step % a.log_every == 0 or step == total:
                el = time.time() - t0
                eta = el / step * (total - step)
                log(f"ep {epoch} step {step}/{total} | loss {run['loss'] / run['n']:.3f} "
                    f"(path {run['path_l1'] / run['n']:.2f} m, pick {run['pick'] / run['n']:.2f}) | "
                    f"{step * a.bs * world / el:.1f} moments/s | {el / 60:.1f} min, eta {eta / 60:.1f} min "
                    f"(~${(el + eta) / 3600 * a.price:.2f} total at ${a.price}/h)", flush=True)
                run = {"loss": 0.0, "path_l1": 0.0, "pick": 0.0, "n": 0}
            if step >= total:
                break

        if main_proc:  # only one process scores + saves; the others wait at the barrier
            m = evaluate(model, val_dl, dev, amp)
            log(f"== epoch {epoch} step {step} | {'train' if a.overfit else 'val'}: {fmt(m)}", flush=True)
            ck = {"model": model.state_dict(), "args": vars(a), "epoch": epoch, "step": step, "metrics": m}
            torch.save(ck, a.out)
            if m["RFS"] == m["RFS"] and m["RFS"] > best_rfs:  # (x == x is False for NaN)
                best_rfs = m["RFS"]
                torch.save(ck, a.out.replace(".pt", "_best.pt"))
        if world > 1:
            dist.barrier()
    log(f"DONE in {(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
