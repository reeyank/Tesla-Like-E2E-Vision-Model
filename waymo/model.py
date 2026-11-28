"""Step 4b: the driving model.

    8 photos --[Eyes]--> feature tiles --[MapBuilder]--> 32x32 top-down grid
             --[Memory]--> grid that also knows the last 1 s --[Planner]--> 6 candidate paths + scores

Eyes:       pretrained RegNetY-800MF (ImageNet), frozen; optionally its last block is trained.
MapBuilder: each grid cell is a "question" that attends to all camera tiles. Tiles are tagged
            with the direction they look in (from the camera calibration), so the cells can
            learn which tiles cover their spot.
Memory:     the current grid attends to the grids from 0.5 s and 1.0 s ago (computed without
            gradients, to save memory), tagged with how long ago and where the car was.
Planner:    6 "candidate" questions attend to the grid + the car's motion + the route,
            and each outputs a 20-point path and a confidence score.
blind=True: no cameras at all (baseline): the planner only sees motion + route.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import RegNet_Y_800MF_Weights, regnet_y_800mf

from data import CAMS, MEM_BACK, N_FUT

D = 256                       # width of every token
HEADS = 8
N_MODES = 6                   # candidate paths
BEV = 32                      # map is BEV x BEV cells
BEV_X = (-32.0, 64.0)         # meters behind/ahead covered by the map (3 m cells)
BEV_Y = (-48.0, 48.0)         # meters right/left
STRIDE = 16                   # one feature tile = 16x16 pixels
STEP_M = 2.5                  # the planner predicts per-step moves in units of 2.5 m (10 m/s * 0.25 s)
EGO_SCALE = torch.tensor([20.0, 20.0, 10.0, 10.0, 3.0, 3.0])  # meters, m/s, m/s^2 -> roughly [-1, 1]


def fourier(x, n=8):
    """Smooth multi-frequency encoding of small numbers, (..., k) -> (..., k * 2n)."""
    freqs = (2.0 ** torch.arange(n, device=x.device)) * math.pi / 4
    x = x[..., None] * freqs
    return torch.cat([x.sin(), x.cos()], -1).flatten(-2)


def mlp(i, o, hidden=D):
    return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, o))


class Block(nn.Module):
    """Transformer layer: (optionally) look at another set of tokens, then at each other, then think."""

    def __init__(self, cross=True):
        super().__init__()
        self.cross = nn.MultiheadAttention(D, HEADS, batch_first=True) if cross else None
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.self_attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.ff = mlp(D, D, 4 * D)

    def forward(self, q, q_pos, kv=None, kv_pos=None, kv_mask=None):
        if self.cross is not None:
            h = self.n1(q) + q_pos
            q = q + self.cross(h, kv + kv_pos, kv, key_padding_mask=kv_mask, need_weights=False)[0]
        h = self.n2(q)
        q = q + self.self_attn(h + q_pos, h + q_pos, h, need_weights=False)[0]
        return q + self.ff(self.n3(q))


class Eyes(nn.Module):
    """Pretrained CNN: photo (3, 288, 256) -> 18 x 16 tiles of D numbers each."""

    def __init__(self, pretrained=True):
        super().__init__()
        net = regnet_y_800mf(weights=RegNet_Y_800MF_Weights.IMAGENET1K_V2 if pretrained else None)
        t = net.trunk_output
        self.body = nn.Sequential(net.stem, t.block1, t.block2, t.block3)  # stops at 1/16 size, 320 ch
        self.last = t.block3[-1]
        self.proj = nn.Conv2d(320, D, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.body.requires_grad_(False)

    def unfreeze_last(self):
        self.last.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.body.eval()  # keep ImageNet's batch-norm statistics fixed
        return self

    def forward(self, x):
        x = (x.float() / 255 - self.mean) / self.std
        return self.proj(self.body(x))


def camera_rays(intr, extr, h, w):
    """Direction (in car coordinates) each tile looks in + the camera position. -> (..., h*w, 6)

    Waymo camera frame: x out of the lens, y left, z up. So pixel (u, v) looks along
    (1, -(u - cu)/fu, -(v - cv)/fv), which the extrinsic rotates into car coordinates.
    """
    dev = intr.device
    v = (torch.arange(h, device=dev) + 0.5) * STRIDE
    u = (torch.arange(w, device=dev) + 0.5) * STRIDE
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    fu, fv, cu, cv = (t[..., None, None] for t in intr.unbind(-1))
    d = torch.stack([torch.ones_like(uu * fu), -(uu - cu) / fu, -(vv - cv) / fv], -1)  # (..., h, w, 3)
    d = torch.einsum("...ij,...hwj->...hwi", extr[..., :3, :3], d)
    d = F.normalize(d, dim=-1)
    o = (extr[..., None, None, :3, 3] / 5).expand_as(d)
    return torch.cat([d, o], -1).flatten(-3, -2)


class MapBuilder(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        xs = torch.linspace(*BEV_X, BEV + 1)[:-1] + (BEV_X[1] - BEV_X[0]) / BEV / 2
        ys = torch.linspace(*BEV_Y, BEV + 1)[:-1] + (BEV_Y[1] - BEV_Y[0]) / BEV / 2
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        r = torch.sqrt(gx ** 2 + gy ** 2)
        cell = torch.stack([gx / 48, gy / 48, gx / r, gy / r, torch.log1p(r) / 4], -1).view(-1, 5)
        self.register_buffer("cell", cell)
        self.cell_mlp = mlp(5 * 16, D)
        self.ray_mlp = mlp(6 * 16, D)
        self.query = nn.Parameter(torch.randn(BEV * BEV, D) * 0.02)
        self.kv_norm = nn.LayerNorm(D)
        self.blocks = nn.ModuleList(Block() for _ in range(layers))

    def cell_pos(self):
        return self.cell_mlp(fourier(self.cell))  # (BEV*BEV, D)

    def forward(self, feats, heights, intr, extr):
        """feats (N, 8, D, h, w), heights (N, 8), intr (N, 8, 4), extr (N, 8, 4, 4) -> (N, BEV*BEV, D)"""
        n, c, _, h, w = feats.shape
        tok = self.kv_norm(feats.permute(0, 1, 3, 4, 2).reshape(n, c * h * w, D))
        kpos = self.ray_mlp(fourier(camera_rays(intr, extr, h, w).reshape(n, c * h * w, 6)))
        row = (torch.arange(h, device=feats.device) + 0.5) * STRIDE
        ignore = (row[None, None, :, None] >= heights[..., None, None]).expand(n, c, h, w).reshape(n, -1)
        qpos = self.cell_pos().expand(n, -1, -1)
        q = self.query.expand(n, -1, -1)
        for blk in self.blocks:
            q = blk(q, qpos, tok, kpos, ignore)
        return q


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.when = nn.Embedding(len(MEM_BACK), D)
        self.pose_mlp = mlp(3 * 16, D)
        self.null = nn.Parameter(torch.zeros(1, 1, D))  # "nothing to remember" (start of a drive)
        self.block = Block()

    def forward(self, cur, cur_pos, past, past_ok, mem_pose, cell_pos):
        """cur (B, BEV*BEV, D); past (B, M, BEV*BEV, D); past_ok (B, M); mem_pose (B, M, 3)"""
        b, m = past.shape[:2]
        # shrink old grids 2x per side (32x32 -> 16x16) to keep this cheap
        p = past.view(b * m, BEV, BEV, D).permute(0, 3, 1, 2)
        p = F.avg_pool2d(p, 2).flatten(2).transpose(1, 2).view(b, m, -1, D)
        cp = F.avg_pool2d(cell_pos.T.reshape(1, D, BEV, BEV), 2).flatten(2)[0].T  # (BEV*BEV/4, D)
        pose = mem_pose / torch.tensor([20.0, 20.0, math.pi], device=mem_pose.device)
        kpos = cp[None, None] + self.when.weight[None, :, None] + self.pose_mlp(fourier(pose))[:, :, None]
        kv, kpos = p.reshape(b, -1, D), kpos.reshape(b, -1, D)
        ignore = (~past_ok)[:, :, None].expand(-1, -1, p.shape[2]).reshape(b, -1)
        kv = torch.cat([self.null.expand(b, -1, -1), kv], 1)
        kpos = torch.cat([torch.zeros_like(kv[:, :1]), kpos], 1)
        ignore = torch.cat([torch.zeros_like(ignore[:, :1]), ignore], 1)
        return self.block(cur, cur_pos, kv, kpos, ignore)


class Planner(nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        self.modes = nn.Parameter(torch.randn(N_MODES, D) * 0.02)
        self.intent = nn.Embedding(4, D)
        self.ego_mlp = mlp(16 * 6, D)
        self.ego_null = nn.Parameter(torch.zeros(D))
        self.blocks = nn.ModuleList(Block() for _ in range(layers))
        self.out_norm = nn.LayerNorm(D)
        self.path_head = mlp(D, N_FUT * 2)
        self.path_enc = mlp(N_FUT * 2, D)       # lets the picker see each candidate's actual path
        self.score_head = mlp(2 * D, 1)

    def forward(self, scene, scene_pos, ego, intent, ego_drop=0.0):
        b = ego.shape[0]
        e = self.ego_mlp((ego / EGO_SCALE.to(ego.device)).flatten(1))
        if self.training:  # sometimes hide the car's motion, so it must use its eyes
            hide = torch.rand(b, 1, device=ego.device) < ego_drop
            e = torch.where(hide, self.ego_null.expand(b, -1), e)
        i = self.intent(intent)
        kv = torch.cat([scene, e[:, None], i[:, None]], 1)
        kpos = torch.cat([scene_pos, torch.zeros_like(kv[:, :2])], 1)
        qpos = self.modes.expand(b, -1, -1)
        q = qpos + e[:, None] + i[:, None]
        for blk in self.blocks:
            q = blk(q, qpos, kv, kpos)
        q = self.out_norm(q)
        paths = (self.path_head(q).view(b, N_MODES, N_FUT, 2) * STEP_M).cumsum(2)
        # the picker judges each candidate from its summary + the path it drew (detached, so
        # judging never bends the paths themselves)
        seen = self.path_enc((paths.detach() / 20).flatten(2))
        scores = self.score_head(torch.cat([q, seen], -1)).squeeze(-1)
        return paths, scores  # paths (B, 6, 20, 2), scores (B, 6)


class Driver(nn.Module):
    def __init__(self, blind=False, pretrained=True):
        super().__init__()
        self.blind = blind
        if blind:
            self.scene = nn.Parameter(torch.randn(16, D) * 0.02)
        else:
            self.eyes = Eyes(pretrained)
            self.mapper = MapBuilder()
            self.memory = Memory()
        self.planner = Planner()

    def see(self, images, heights, intr, extr):
        """images (N, 8, 3, H, W) -> map (N, BEV*BEV, D)"""
        n = images.shape[0]
        f = self.eyes(images.flatten(0, 1))
        return self.mapper(f.view(n, len(CAMS), *f.shape[1:]), heights, intr, extr)

    def forward(self, batch, ego_drop=0.0):
        ego, intent = batch["ego"], batch["intent"]
        b = ego.shape[0]
        if self.blind:
            scene = self.scene.expand(b, -1, -1)
            return self.planner(scene, torch.zeros_like(scene), ego, intent, ego_drop)

        img, hts, intr, extr, ok = (batch[k] for k in ("images", "heights", "intr", "extr", "frame_ok"))
        cur = self.see(img[:, 0], hts[:, 0], intr[:, 0], extr[:, 0])
        m = img.shape[1] - 1
        past = torch.zeros(b, m, *cur.shape[1:], device=cur.device, dtype=cur.dtype)
        sel = ok[:, 1:].reshape(-1).nonzero().squeeze(1)  # only look at memory moments that exist
        if len(sel):
            with torch.no_grad():
                flat = lambda x: x[:, 1:].flatten(0, 1)[sel]  # noqa: E731
                seen = self.see(flat(img), flat(hts), flat(intr), flat(extr))
            past.view(b * m, *cur.shape[1:])[sel] = seen.to(past.dtype)
        cell_pos = self.mapper.cell_pos()
        pos = cell_pos.expand(b, -1, -1)
        cur = self.memory(cur, pos, past, ok[:, 1:], batch["mem_pose"], cell_pos)
        return self.planner(cur, pos, ego, intent, ego_drop)


PICK_TEMP = 0.2  # meters: candidates within ~this of the best one share the credit
PICK_WEIGHT = 2.0  # how much the picking lesson counts vs. the drawing lesson


def driving_loss(paths, scores, future):
    """Only the candidate closest to what the driver did gets pulled toward it ("winner takes all").
    The picker learns soft credit: each candidate's share falls off with how far it is from the
    real path, so near-ties split the credit instead of one arbitrary winner taking it all."""
    err = (paths - future[:, None]).abs().mean((-1, -2))  # (B, 6) average meters off
    best = err.argmin(1)
    reg = err.gather(1, best[:, None]).mean()
    target = F.softmax(-err.detach() / PICK_TEMP, 1)
    pick = F.cross_entropy(scores, target)
    return reg + PICK_WEIGHT * pick, {"path_l1": reg.item(), "pick": pick.item()}
