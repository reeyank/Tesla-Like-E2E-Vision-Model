"""Step 9: turn predict.py's output into the file you upload to Waymo's leaderboard.

    uv run python waymo/make_submission.py --preds outputs/waymo/preds_test.npz \
        --account you@example.com --method-name tinydriver-bev --authors "Your Name" \
        --out outputs/waymo/submission

Produces <out>/mysubmission.binproto-00000-of-00001 ... (binary E2EDChallengeSubmission protos) and
<out>.tar.gz. Waymo's server only finds shards named *.binproto-XXXXX-of-YYYYY; the tutorial's
"part0" names fail with "No shards found" (waymo-open-dataset issues #936, #943).
Upload the .tar.gz at waymo.com/open (E2E driving challenge -> Submit).
"""
import argparse
import math
import os
import shutil
import sys
import tarfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pb"))
from waymo_open_dataset.protos import end_to_end_driving_submission_pb2 as sub_pb2  # noqa: E402

DESCRIPTION = (
    "Camera-only end-to-end planner. Frozen ImageNet RegNetY-800MF on 8 cameras (256 px) -> "
    "32x32 bird's-eye-view grid built by cross-attention with camera-ray embeddings -> temporal "
    "memory over the last 1 s -> transformer planner with 6 candidate paths and a learned picker. "
    "Trained only on the WOD E2E training split.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preds", required=True)
    p.add_argument("--out", default="outputs/waymo/submission")
    p.add_argument("--account", required=True, help="the email you registered at waymo.com/open with")
    p.add_argument("--method-name", required=True)
    p.add_argument("--authors", nargs="+", required=True)
    p.add_argument("--affiliation", default="Independent")
    p.add_argument("--method-link", default="")
    p.add_argument("--description", default=DESCRIPTION)
    p.add_argument("--num-params", default="10M")
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()

    d = np.load(a.preds)
    names, paths = d["names"], d["paths"]
    assert paths.shape[1:] == (20, 2) and np.isfinite(paths).all() and len(set(names)) == len(names)

    preds = [sub_pb2.FrameTrajectoryPredictions(
        frame_name=str(n),
        trajectory=sub_pb2.TrajectoryPrediction(pos_x=p[:, 0].tolist(), pos_y=p[:, 1].tolist()))
        for n, p in zip(names, paths)]

    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    per = math.ceil(len(preds) / a.shards)
    shard = lambda i: os.path.join(a.out, f"mysubmission.binproto-{i:05d}-of-{a.shards:05d}")  # noqa: E731
    for i in range(a.shards):
        s = sub_pb2.E2EDChallengeSubmission(predictions=preds[i * per:(i + 1) * per])
        s.submission_type = sub_pb2.E2EDChallengeSubmission.SubmissionType.E2ED_SUBMISSION
        s.account_name = a.account
        s.unique_method_name = a.method_name
        s.authors[:] = a.authors
        s.affiliation = a.affiliation
        s.method_link = a.method_link
        s.description = a.description
        s.uses_public_model_pretraining = False  # this field asks about LLM/VLM pretraining: none used
        s.num_model_parameters = a.num_params
        with open(shard(i), "wb") as f:
            f.write(s.SerializeToString())

    tar = a.out.rstrip("/") + ".tar.gz"
    # plain GNU tar like the tutorial's `tar cvf` + gzip: no PAX headers or Mac file attributes
    def clean(ti):
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mtime = int(ti.mtime)
        ti.pax_headers = {}
        return ti
    with tarfile.open(tar, "w:gz", format=tarfile.GNU_FORMAT) as t:
        t.add(a.out, arcname=os.path.basename(a.out.rstrip("/")), filter=clean)

    # read it back to make sure it's valid
    n = 0
    for i in range(a.shards):
        s = sub_pb2.E2EDChallengeSubmission.FromString(open(shard(i), "rb").read())
        n += len(s.predictions)
        assert all(len(x.trajectory.pos_x) == 20 for x in s.predictions)
    assert n == len(preds)
    print(f"{n} frame predictions in {a.shards} parts -> {tar} ({os.path.getsize(tar) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
