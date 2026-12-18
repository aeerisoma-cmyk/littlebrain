"""Six two-dimensional problems a network has to learn to separate."""

from __future__ import annotations

import math
import random

__all__ = ["DATASETS", "PALETTES", "RAMPS", "make_dataset"]


def _gauss(rng, sigma):
    return rng.gauss(0.0, sigma) if sigma > 0 else 0.0


def _xor(rng, n, noise):
    points, labels = [], []
    for _ in range(n):
        sx = 1 if rng.random() < 0.5 else -1
        sy = 1 if rng.random() < 0.5 else -1
        points.append((sx * 0.55 + _gauss(rng, noise), sy * 0.55 + _gauss(rng, noise)))
        labels.append(0 if sx == sy else 1)
    return points, labels


def _circles(rng, n, noise):
    points, labels = [], []
    for i in range(n):
        if i % 2 == 0:
            r = rng.uniform(0.02, 0.38)
            label = 0
        else:
            r = rng.uniform(0.66, 0.96)
            label = 1
        a = rng.uniform(0.0, 2.0 * math.pi)
        points.append((r * math.cos(a) + _gauss(rng, noise),
                       r * math.sin(a) + _gauss(rng, noise)))
        labels.append(label)
    return points, labels


def _moons(rng, n, noise):
    points, labels = [], []
    for i in range(n):
        a = rng.uniform(0.0, math.pi)
        if i % 2 == 0:
            points.append((0.55 * math.cos(a) - 0.1 + _gauss(rng, noise),
                           0.55 * math.sin(a) - 0.15 + _gauss(rng, noise)))
            labels.append(0)
        else:
            points.append((0.55 * math.cos(a + math.pi) + 0.45 + _gauss(rng, noise),
                           0.55 * math.sin(a + math.pi) + 0.15 + _gauss(rng, noise)))
            labels.append(1)
    return points, labels


def _spiral(rng, n, noise):
    points, labels = [], []
    half = max(1, n // 2)
    for i in range(n):
        arm = i % 2
        t = (i // 2) / half
        r = 0.08 + 0.88 * t
        theta = 3.4 * math.pi * t + (math.pi if arm else 0.0)
        theta += _gauss(rng, noise)
        points.append((r * math.cos(theta) + _gauss(rng, noise * 0.5),
                       r * math.sin(theta) + _gauss(rng, noise * 0.5)))
        labels.append(arm)
    return points, labels


def _rings(rng, n, noise):
    points, labels = [], []
    bands = [(0.05, 0.26), (0.40, 0.60), (0.74, 0.95)]
    for i in range(n):
        lo, hi = bands[i % 3]
        r = rng.uniform(lo, hi)
        a = rng.uniform(0.0, 2.0 * math.pi)
        points.append((r * math.cos(a) + _gauss(rng, noise),
                       r * math.sin(a) + _gauss(rng, noise)))
        labels.append((i % 3) % 2)
    return points, labels


def _checker(rng, n, noise):
    points, labels = [], []
    for _ in range(n):
        x = rng.uniform(-0.98, 0.98)
        y = rng.uniform(-0.98, 0.98)
        cx = int((x + 1.0) * 2.0)
        cy = int((y + 1.0) * 2.0)
        points.append((x + _gauss(rng, noise), y + _gauss(rng, noise)))
        labels.append((cx + cy) % 2)
    return points, labels


_BUILDERS = {
    "xor": _xor,
    "circles": _circles,
    "moons": _moons,
    "spiral": _spiral,
    "rings": _rings,
    "checker": _checker,
}

DATASETS = tuple(_BUILDERS)

# Colour ramps for the decision surface. Each one runs from "the network says 0"
# to "the network says 1" through colours that stay alive in the middle, so the
# boundary reads as a gradient instead of a mud-coloured smear.
RAMPS = {
    "ember": (
        (6, 6, 18), (26, 12, 58), (66, 10, 104), (106, 23, 110), (147, 38, 103),
        (188, 55, 84), (223, 84, 52), (247, 145, 26), (253, 213, 96),
    ),
    "lagoon": (
        (4, 12, 26), (8, 38, 66), (10, 66, 96), (8, 96, 116), (10, 128, 124),
        (34, 160, 116), (86, 190, 98), (158, 214, 74), (212, 238, 118),
    ),
    "orchid": (
        (8, 6, 22), (34, 12, 62), (74, 18, 104), (116, 30, 130), (158, 48, 138),
        (198, 74, 128), (228, 110, 108), (246, 156, 84), (252, 210, 120),
    ),
    "tide": (
        (2, 10, 24), (6, 34, 60), (10, 62, 92), (14, 92, 118), (20, 122, 136),
        (48, 152, 140), (104, 182, 128), (172, 208, 108), (208, 234, 132),
    ),
}

PALETTES = {
    "spiral": "ember",
    "circles": "lagoon",
    "moons": "tide",
    "xor": "orchid",
    "rings": "lagoon",
    "checker": "ember",
}


def make_dataset(name="spiral", n=240, seed=0, noise=0.05):
    """Return (points, labels) for a named dataset. Deterministic in `seed`."""
    if name not in _BUILDERS:
        raise ValueError(
            "unknown dataset %r (choose from %s)" % (name, ", ".join(DATASETS))
        )
    if n < 4:
        raise ValueError("need at least 4 points")
    rng = random.Random(seed)
    return _BUILDERS[name](rng, n, noise)
