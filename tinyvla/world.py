"""A tiny top-down driving world.

A robot drives around a square arena that contains a few colored landmarks.
It gets an instruction ("drive to the blue circle") and an egocentric
bird's-eye camera image (the robot always sits in the center, facing up),
and must output (steer, throttle). Driving over the wrong landmark ends the
episode as a failure, so it also has to steer around distractors.

This file is the "real world" + the expert driver whose behavior we clone.
"""
import numpy as np

COLORS = {
    "red": (230, 60, 60),
    "green": (60, 200, 80),
    "blue": (70, 110, 240),
    "yellow": (240, 210, 60),
}
SHAPES = ("square", "circle")
TEMPLATES = (
    "go to the {t}", "drive to the {t}", "navigate to the {t}",
    "head to the {t}", "find the {t}", "park at the {t}",
)

ARENA = 1.0      # arena spans [-ARENA, ARENA] in x and y
IMG = 96         # camera image is IMG x IMG pixels
VIEW = 2.0       # camera sees VIEW units ahead/behind/left/right (covers whole arena)
OBJ_R = 0.16     # landmark half-size
REACH = 0.20     # center distance that counts as "arrived"
DT = 0.1         # seconds per step
MAX_SPEED = 0.6  # units / s at throttle 1
MAX_TURN = 3.0   # rad / s at steer +-1
MAX_STEPS = 150

# ---- word-level tokenizer (our "language model vocabulary") -------------------
_words = {w for t in TEMPLATES for w in t.replace("{t}", "").split()}
VOCAB = ["<pad>"] + sorted(_words | set(COLORS) | set(SHAPES) | {"one"})
WORD2ID = {w: i for i, w in enumerate(VOCAB)}
MAX_TOKENS = 8


def tokenize(text: str) -> np.ndarray:
    ids = [WORD2ID[w] for w in text.lower().split()][:MAX_TOKENS]
    return np.array(ids + [0] * (MAX_TOKENS - len(ids)), dtype=np.int64)


# ---- precomputed egocentric pixel grid ---------------------------------------
_c = (np.arange(IMG) + 0.5) / IMG * 2 - 1
_FWD = np.repeat((-_c * VIEW)[:, None], IMG, axis=1)   # row 0 = far ahead
_LEFT = np.repeat((-_c * VIEW)[None, :], IMG, axis=0)  # col 0 = far left
_ROBOT = (_FWD > -0.12) & (_FWD < 0.16) & (np.abs(_LEFT) < 0.5 * (0.16 - _FWD))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class World:
    def __init__(self, seed=None, n_objects=4):
        self.rng = np.random.default_rng(seed)
        self.n_objects = n_objects

    # -- episode setup ---------------------------------------------------------
    def reset(self, target=None):
        r = self.rng
        combos = [(c, s) for c in COLORS for s in SHAPES]
        pick = r.choice(len(combos), self.n_objects, replace=False)
        self.objects = [combos[i] for i in pick]
        self.obj_pos = self._spread(self.n_objects, 0.8, 0.5)
        while True:
            p = r.uniform(-0.85, 0.85, 2)
            if np.min(np.linalg.norm(self.obj_pos - p, axis=1)) > 0.45:
                break
        self.pos, self.theta = p, r.uniform(-np.pi, np.pi)
        self.target = int(r.integers(self.n_objects)) if target is None else target
        self.instruction = self._describe(self.target)
        self.t = 0
        return self.render()

    def _spread(self, n, lim, min_sep):
        while True:
            pts = self.rng.uniform(-lim, lim, (n, 2))
            d = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(n) * 9
            if d.min() > min_sep:
                return pts

    def _describe(self, i):
        color, shape = self.objects[i]
        same_color = sum(c == color for c, _ in self.objects)
        # Sometimes say "the red one" when color alone is unambiguous.
        name = f"{color} one" if same_color == 1 and self.rng.random() < 0.25 else f"{color} {shape}"
        return self.rng.choice(TEMPLATES).format(t=name)

    # -- dynamics (unicycle model, like a differential-drive robot) ------------
    def step(self, action):
        steer = float(np.clip(action[0], -1, 1))
        throttle = float(np.clip(action[1], 0, 1))
        self.theta = _wrap(self.theta + steer * MAX_TURN * DT)
        v = throttle * MAX_SPEED * DT
        self.pos = np.clip(self.pos + v * np.array([np.cos(self.theta), np.sin(self.theta)]),
                           -ARENA + 0.05, ARENA - 0.05)
        self.t += 1
        d = np.linalg.norm(self.obj_pos - self.pos, axis=1)
        hit = int(np.argmin(d)) if d.min() < REACH else None
        success = hit == self.target
        done = hit is not None or self.t >= MAX_STEPS
        info = {"success": success, "wrong": hit is not None and not success,
                "timeout": hit is None and done}
        return self.render(), done, info

    # -- camera -----------------------------------------------------------------
    def render(self):
        c, s = np.cos(self.theta), np.sin(self.theta)
        X = self.pos[0] + _FWD * c - _LEFT * s
        Y = self.pos[1] + _FWD * s + _LEFT * c
        img = np.empty((IMG, IMG, 3), np.uint8)
        img[:] = (12, 12, 16)
        inside = (np.abs(X) <= ARENA) & (np.abs(Y) <= ARENA)
        img[inside] = (45, 45, 55)
        gx = np.abs((X + ARENA) % 0.5 - 0.25) > 0.22
        gy = np.abs((Y + ARENA) % 0.5 - 0.25) > 0.22
        img[inside & (gx | gy)] = (75, 75, 90)
        for (color, shape), (ox, oy) in zip(self.objects, self.obj_pos):
            dx, dy = X - ox, Y - oy
            if shape == "square":
                m = np.maximum(np.abs(dx), np.abs(dy)) < OBJ_R
            else:
                m = dx * dx + dy * dy < OBJ_R * OBJ_R
            img[m] = COLORS[color]
        img[_ROBOT] = (255, 255, 255)
        return img

    # -- privileged expert (knows exact positions; the model only sees pixels) --
    def expert_action(self):
        to_t = self.obj_pos[self.target] - self.pos
        dist = np.linalg.norm(to_t)
        desired = to_t / dist
        for j, o in enumerate(self.obj_pos):
            if j == self.target:
                continue
            away = self.pos - o
            d = np.linalg.norm(away)
            if d < 0.48 and d < dist:
                w = (0.48 - d) / 0.48
                perp = np.array([-away[1], away[0]]) / d
                if perp @ desired < 0:
                    perp = -perp
                desired = desired + 2.5 * w * (0.6 * away / d + perp)
        err = _wrap(np.arctan2(desired[1], desired[0]) - self.theta)
        steer = np.clip(2.5 * err, -1, 1)
        throttle = np.clip(1 - abs(err) / 1.0, 0.15, 1) * np.clip(dist / 0.4, 0.4, 1)
        return np.array([steer, throttle], dtype=np.float32)
