# Phase 2: Teaching the model "what's actually where" (occupancy)

**Status:** parked. Phase 1 uses only the end-to-end (E2E) dataset. Come back to this once the phase 1 driver works end to end.

## Why

In phase 1 the bird's-eye-view (BEV) map inside the model is learned *indirectly*. The only training signal is "did you predict the right 5-second path?" Nothing tells the model "there is a car at this spot." Tesla-style systems instead supervise the map directly with 3D ground truth, which gives a much better world model and makes driving easier to learn.

Phase 2 adds that direct supervision using Waymo's main perception dataset, which has lidar scans and 3D boxes.

## The plan

1. **Pretrain the map (new).** Cameras → backbone → BEV transformer → *occupancy head*.
   The occupancy head predicts, for every BEV cell (and optionally height slices): is it occupied, and by what (vehicle / pedestrian / cyclist / other).
   Answer keys come from lidar + 3D boxes.
2. **Teach driving (phase 1, reused).** Keep the pretrained backbone + BEV transformer, attach the temporal memory + planner, and train on the E2E dataset to predict the 5-second path.
3. **Optional: train both at once.** Mix both datasets and use both losses together (occupancy + path), so the map stays grounded while the planner learns.

## Data: Waymo Open Dataset, perception v2.0.1

- **Bucket:** `gs://waymo_open_dataset_v_2_0_1/`
  ([console](https://console.cloud.google.com/storage/browser/waymo_open_dataset_v_2_0_1))
- **Format:** Apache Parquet, split into *components*. You download only the tables you need, per segment.
- **Components we'd need:**
  - `camera_image` (JPEGs)
  - `camera_calibration`
  - `lidar` (range images → 3D points)
  - `lidar_calibration`
  - `lidar_box` (3D boxes with class labels)
  - `vehicle_pose`
- **Size:** no official total is published. Measure with `gcloud storage du` before downloading. Start with a subset (e.g. 100 training segments + 20 validation segments) and only grow if it helps.
- **Tutorial:** https://github.com/waymo-research/waymo-open-dataset/blob/master/tutorial/tutorial_v2.ipynb
- **License:** the same Waymo non-commercial license as E2E (https://waymo.com/open/terms/).

## Making the answer keys (occupancy labels)

For each frame:

1. Convert lidar range images into a 3D point cloud in the car's frame (`vehicle_pose` + calibration).
2. Voxelize: split the area around the car into a grid (e.g. 64×64 BEV cells at 1 m each, × a few height slices). A cell is *occupied* if lidar points land in it (ignoring the ground).
3. Paint semantics from the 3D boxes: cells inside a vehicle / pedestrian / cyclist box get that class.
4. Mark *unknown* cells (not seen by lidar, e.g. behind a truck) so they're ignored by the loss rather than counted as "empty."

## Things to watch out for

- **Different camera rigs.** The perception dataset has **5 cameras**, while E2E has **8 cameras** covering 360°. The BEV transformer must not assume a fixed camera count. Encode each camera's position and direction from its calibration and let BEV queries attend over whatever cameras are present.
- **Different time periods and cities** between datasets. Expect some domain gap, and watch validation on E2E specifically.
- **Compute.** Lidar processing and voxelizing is heavy CPU work. Do it once, offline, and save compact label grids. Never recompute it during training.

## How we'll know it worked

- The occupancy head's IoU (overlap with ground truth) on held-out perception segments.
- Most importantly: does the phase 1 driving score (RFS / ADE on the E2E validation set) improve when starting from the occupancy-pretrained map compared with without it? This is the comparison that matters.
