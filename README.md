# Tesla-Like E2E Vision Model

**A camera-only, end-to-end driving model: 8 camera images go in, a 5-second driving plan comes out.**
It's built in the style of Tesla FSD v12: no hand-written rules, no HD map, no lidar. The model builds its own
bird's-eye view of the scene from the cameras, remembers the last second, and plans a path.
It was trained from scratch (apart from an ImageNet backbone) on the
[Waymo Open Dataset end-to-end driving challenge](https://waymo.com/open/challenges/2025/e2e-driving/) and scored
by Waymo's official evaluation server.

<p align="center">
  <img src="docs/demo.gif" alt="The model driving through unseen Waymo drives: three front cameras with the planned path drawn on the road, and a bird's-eye view of the candidate paths" width="100%">
</p>

<p align="center"><sub>
The trained model on validation drives it never saw. <b>Cyan</b> is the model's plan, <b>dashed orange</b> is what the
human driver actually did, and <b>purple</b> lines are the other candidate plans it considered.
Full-length video (3 drives, real time): <a href="docs/demo.mp4">docs/demo.mp4</a>
</sub></p>

| | |
|---|---|
| **Official test score (Rater Feedback Score)** | **7.71 / 10**, evaluated by Waymo on 1,505 held-out drives (203,776 predictions) |
| **ADE at 3 s / 5 s** | 1.35 m / 3.03 m |
| **Model size** | 10M parameters (7.3M trained) |
| **Inputs** | 8 surround cameras at 256 px, the car's last 4 s of motion, a route hint (straight / left / right) |
| **Output** | 6 candidate trajectories × 20 waypoints (5 s at 4 Hz) plus a learned picker |
| **Training** | 83,508 driving moments from 2,037 drives; 73 min on 4× A100; about $24 of cloud compute in total |

---

## How it works

```mermaid
flowchart LR
    A["8 cameras<br/>256 px each"] --> B["Image backbone<br/>RegNetY-800MF<br/>(ImageNet, frozen)"]
    B --> C["BEV map builder<br/>1,024 grid-cell queries<br/>cross-attend to image tiles<br/>tagged with camera rays"]
    C --> D["Temporal memory<br/>attends to the BEV grids<br/>from 0.5 s and 1.0 s ago"]
    E["Ego motion (last 4 s)<br/>+ route intent"] --> F
    D --> F["Transformer planner<br/>6 trajectory queries"]
    F --> G["6 candidate paths<br/>20 waypoints each"]
    G --> H["Picker<br/>scores each path"]
    H --> I["Final 5 s plan"]
```

**1. Eyes: image features.** Each of the 8 camera images goes through a pretrained RegNetY-800MF, cut off at
stride 16. Every 16×16-pixel tile becomes a feature vector. The backbone stays frozen for most of training,
which keeps 8 cameras × 3 time steps affordable.

**2. Map builder: cameras to a bird's-eye view.** A 32×32 grid covers 96 m × 96 m around the car (3 m cells,
reaching 64 m ahead). Each grid cell is a learned *query* that cross-attends to every image tile from all 8
cameras. To let a cell know which tiles can see its patch of ground, each tile is tagged with the 3D ray it looks
along. That ray comes from the camera calibration, in the style of PETR. Nothing tells the model
where the cars or lanes are. The map is learned only from "did you plan the right path?"

**3. Memory: the last second.** The same map is built for the frames 0.5 s and 1.0 s ago (without gradients,
to save memory). The current map then attends to those older maps, which are tagged with how long ago they were
seen and where the car was then. This is what lets the model perceive motion: who is moving, how fast, and where.

**4. Planner: six candidate futures.** Six trajectory queries attend to the map, the car's own motion history and
the route hint. Each one produces a 20-point path as cumulative per-step moves. Driving is multimodal
(you could yield or go, change lanes now or later), so the model proposes several plans instead of averaging them
into one bad one.

**5. Picker: choose one.** A small head scores each candidate after *seeing* its path, and the top-scoring
path is submitted.

### Training objective

- **Winner-takes-all L1:** only the candidate closest to the human's real path is trained on each example. This
  lets the six candidates specialize in different behaviors.
- **Soft picker targets:** the picker is trained with cross-entropy against `softmax(−error / 0.2)` over the six
  candidates, rather than a hard one-hot "the best one". It sees the candidate paths with gradients stopped, so it
  learns to judge plans without distorting them.
- **Ego dropout (30%):** the car's own motion history is randomly hidden. Without this, the model learns to
  extrapolate its own speed and ignore the cameras. This is the well-known "copycat" problem in driving imitation.

---

## Results

### Official Waymo test set

<p align="center"><img src="docs/results.png" alt="Bar chart of official test-set Rater Feedback Score by scenario type" width="85%"></p>

The **Rater Feedback Score** (RFS) is the challenge's main metric. For each test moment, human experts rated
several possible trajectories from 0 to 10. A predicted path earns the score of the rated path it stays close to,
inside a speed-dependent "trust region" at 3 s and 5 s, and loses score quickly outside it (with a floor of 4).

| Scenario | RFS | | Scenario | RFS |
|---|---|---|---|---|
| **Average** | **7.71** | | Cut In | 7.75 |
| Construction | 8.32 | | Cyclist | 7.64 |
| Single Lane Maneuver | 8.24 | | Pedestrian | 7.62 |
| Intersection | 7.90 | | Others | 7.58 |
| Foreign Object Debris | 7.90 | | Multi Lane Maneuver | 7.49 |
| Special Vehicle | 7.90 | | Spotlight (rare, hard events) | 6.46 |

### Validation set: ablations and baselines

All 479 validation drives (21,793 moments, 479 expert-rated), using the official RFS formula re-implemented in
[`waymo/evaluate.py`](waymo/evaluate.py).

| Model | RFS ↑ | ADE ↓ | FDE ↓ | minADE (best of 6) ↓ | ADE @3 s vs top-rated ↓ | ADE @5 s vs top-rated ↓ |
|---|---|---|---|---|---|---|
| Constant velocity (keep going at the current speed) | 7.06 | 2.82 m | 7.36 m | – | 1.48 m | 3.33 m |
| Blind planner (same model, **no cameras**) | 7.46 | 1.64 m | 4.72 m | 0.70 m | 1.32 m | 3.11 m |
| **Full model** (submitted) | **7.84** | **1.53 m** | **4.23 m** | **0.68 m** | **1.23 m** | **2.75 m** |
| *Logged human driving (reference)* | *8.18* | – | – | – | *1.34 m* | *2.70 m* |

**What the numbers say**

- **The cameras are doing real work.** Removing them, with the same architecture, the same training and only
  motion plus route as input, drops RFS from 7.84 to 7.46.
  Most of the gain is on what to do 3–5 s ahead, which can't be extrapolated from current speed.
- **The model's 3-second plans are closer to the experts' favorite path than the human's own drive was**
  (1.23 m vs 1.34 m). The experts often preferred a different, equally valid trajectory than the one the
  logged driver took.
- **The picker is the bottleneck.** The best of the six candidates is on average only 0.68 m from the human
  path, but the picked one is 1.53 m away. A better picker is the clearest route to a higher score.
- **Rare events are hardest.** "Spotlight" (unusual, long-tail situations) scores 6.46, about 1.2 points below
  average. That's expected for a 10M-parameter model trained on 83k moments.

---

## Engineering notes

A few things that broke along the way, and how they were fixed:

- **The picker learned nothing at first.** It was trained with a hard "pick the closest one" target, but only
  saw the scene and not the paths themselves, so it couldn't tell the candidates apart. Agreement with the best
  candidate was 21% (one in six is 17%). Letting it see the detached candidate paths and switching to sharpened
  soft targets raised agreement to 88% on a memorization test.
- **Learning rate 6e-4 diverged** at global batch 128 around step 1,500 (path loss 0.84 → 2.63). 3e-4 with a
  500-step warmup and cosine decay was stable. The diverged run's log is kept in [`logs/`](logs/).
- **Too much data for the budget.** The raw dataset is TFRecord shards of 2.6–3.7 GB each. The
  [`shrink.py`](waymo/shrink.py) pipeline streams one shard at a time, resizes the 8 camera images to 256 px
  (scaling the camera intrinsics to match), keeps only what the model needs and deletes the original. That
  brings it down to about 21 GB. [`regroup.py`](waymo/regroup.py) then regathers each drive's moments in time
  order, since Waymo shuffles them across shards and the memory module needs consecutive frames.
- **Waymo's server rejected the first submission** with "No shards found". The official tutorial names the
  submission shards `part0, part1, …`, but the server only recognizes `*.binproto-00000-of-00001`
  (see waymo-open-dataset issues #936 and #943). [`make_submission.py`](waymo/make_submission.py) now writes
  the names the server expects.
- **Cost control.** Training ran on rented Lambda Cloud GPUs through a small script
  ([`cloud/lambda.sh`](cloud/lambda.sh)). It logs every launch and terminate to a spend ledger and has a
  `guard` command that shuts everything down after N minutes. Total spend for the project was about $24.

---

## Repository layout

```
waymo/
  shrink.py          download + shrink the raw TFRecord shards (one at a time, low disk use)
  regroup.py         gather each drive's moments in time order
  test_shrink.py     tests the pipeline on fake Waymo-shaped data, no download needed
  inspect_shard.py   look inside one raw shard
  data.py            PyTorch dataset: 8 cams x 3 time steps + calibration + ego motion + route
  model.py           the model: Eyes -> MapBuilder -> Memory -> Planner (+ picker)
  train.py           single- or multi-GPU (DDP / torchrun) training, bf16, warmup + cosine
  evaluate.py        ADE / FDE / minADE + Waymo's Rater Feedback Score, baselines
  predict.py         run a checkpoint on every moment of a split
  make_submission.py package predictions as Waymo's submission protos
  demo.py            render the demo video
  pb/                Waymo's generated protobuf classes (Apache 2.0)
cloud/lambda.sh      launch / status / terminate / guard for Lambda Cloud GPUs
logs/                training and evaluation logs from the real runs
docs/                demo video, results chart, phase-2 plan (occupancy pretraining)
tinyvla/             the warm-up project: a tiny vision-language-action model in a 2D sim
```

## Reproducing it

```bash
uv sync                                                     # Python 3.11+, PyTorch

# 1. data (needs a Waymo Open Dataset account; run on a machine with fast internet)
python waymo/shrink.py --split training --out ~/shrunk --workers 24
python waymo/shrink.py --split val --out ~/shrunk --workers 24
python waymo/regroup.py --split training --out ~/shrunk     # and --split val
# point --data at ~/shrunk/segments (default: data/waymo/segments)

# 2. sanity check: can it memorize 2 drives? (runs on a laptop)
uv run python waymo/train.py --overfit 2 --steps 2000 --bs 4 --lr 5e-4

# 3. train (4 GPUs, about 75 min on A100s)
torchrun --nproc_per_node 4 waymo/train.py --bs 32 --workers 28 --out checkpoints/waymo/driver.pt
torchrun --nproc_per_node 4 waymo/train.py --blind --epochs 10 --out checkpoints/waymo/blind.pt   # no-camera baseline

# 4. evaluate, predict, submit
python waymo/evaluate.py --ckpt checkpoints/waymo/driver_best.pt
python waymo/evaluate.py --baseline const_vel
python waymo/predict.py --ckpt checkpoints/waymo/driver_best.pt --split test --out preds_test.npz
python waymo/make_submission.py --preds preds_test.npz --account you@example.com \
    --method-name my-method --authors "Your Name" --out outputs/waymo/submission

# 5. demo video
uv run python waymo/demo.py --find
uv run python waymo/demo.py --drives <drive id> <drive id> --out demo.mp4 --gif demo.gif
```

## What's next

- **Supervise the map directly.** Right now the bird's-eye view is learned only through the planning loss. The
  [phase-2 plan](docs/phase2-occupancy-plan.md) pretrains it on 3D occupancy (from Waymo's lidar and box labels)
  before teaching it to drive, which is how production systems ground their world model.
- **A better picker.** There's a 0.85 m gap between the best candidate and the picked one. Options include
  training it on the rater scores directly, or conditioning it on the route more strongly.
- **Unfreeze more of the backbone** and use higher-resolution cameras for distant objects.

## Acknowledgements and license

Data: [Waymo Open Dataset](https://waymo.com/open/), used under the Waymo Open Dataset License Agreement for
Non-Commercial Use. The demo images come from the dataset, and no dataset files or trained weights are
distributed here. The RFS formula in `evaluate.py` is condensed from Waymo's open-source
`rater_feedback_utils.py` (Apache 2.0). Code in this repository is MIT-licensed (see [LICENSE](LICENSE)).
