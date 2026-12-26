"""Shared settings and helpers for the Trackmania AI."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRACK = "A03-Race"
DATA = ROOT / "runs" / "a03"
LINE_FILE = DATA / "line.npy"          # the road's center line, one point per meter

# The two times the AI is chasing (seconds)
TARGETS = {"Developers": 18.75, "World record": 18.23}

DECIDE_EVERY_MS = 50                   # the AI picks keys 20 times per second
KEYS = ("accelerate", "brake", "left", "right")   # the only 4 inputs it gets


def car_axes(state):
    """Forward, left and up directions of the car, in world space."""
    m = np.array(state.rotation_matrix, dtype=np.float64).reshape(3, 3)
    return m[:, 2], m[:, 0], m[:, 1]


def load_line():
    return np.load(LINE_FILE)


def resample(points, spacing=1.0):
    """Turn a recorded path into evenly spaced points (default 1 meter apart)."""
    pts = np.asarray(points, dtype=np.float64)
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-3:
            keep.append(i)
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0], np.cumsum(seg)])
    targets = np.arange(0, dist[-1], spacing)
    return np.stack([np.interp(targets, dist, pts[:, k]) for k in range(3)], axis=1)
