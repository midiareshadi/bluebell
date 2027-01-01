"""Draws saved layouts side by side: one row per kernel. Columns: the whole graph,
its most tangled part, and two ordinary parts.

Usage: python3 draw.py layout_dir out.png
A layout can be turned or mirrored without changing its meaning, so every drawing is first
turned to match the first one.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ORDER = ["odgi", "original", "original32", "reuse", "group", "group32", "group32r"]
SHOW = ["odgi", "original", "group", "group32"]


def turn(points, ref):
    """Rotate, mirror and shift points to fit ref as well as possible, with no scaling."""
    p, r = points.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((points - p).T @ (ref - r))
    return (points - p) @ (u @ vt)


folder, out = sys.argv[1:3]
names = [n for n in ORDER if n in SHOW and os.path.exists(f"{folder}/{n}.xy")]
if len(names) < 2:
    raise SystemExit(f"need at least two saved layouts in {folder}")
data = {n: np.fromfile(f"{folder}/{n}.xy", dtype=np.float32).reshape(-1, 2, 2).astype(float) for n in names}
total = len(data[names[0]])
width = max(min(20000, total // 5), 2)
first = data[names[0]]


def tangle(lo):
    """Drawn length of a stretch of nodes divided by the space it covers. High means folded."""
    part = first[lo:lo + width]
    space = np.linalg.norm(np.percentile(part.reshape(-1, 2), 98, axis=0) - np.percentile(part.reshape(-1, 2), 2, axis=0))
    return np.linalg.norm(part[:, 1] - part[:, 0], axis=1).sum() / max(space, 1)


worst = max(range(0, total - width + 1, max(width // 4, 1)), key=tangle)
views = [("whole graph", 0, total), (f"most tangled part (from {100 * worst // total}%)", worst, worst + width)]
views += [(f"nodes from {f}%", int(total * f / 100), int(total * f / 100) + width) for f in (20, 80)]

fig, axes = plt.subplots(len(names), len(views), figsize=(4 * len(views), 3.4 * len(names)), squeeze=False)
for col, (title, lo, hi) in enumerate(views):
    ref = data[names[0]][lo:hi].reshape(-1, 2)
    boxes = []
    for row, n in enumerate(names):
        ax, seg = axes[row][col], turn(data[n][lo:hi].reshape(-1, 2), ref)
        pick = seg.reshape(-1, 2, 2)
        pick = pick[:: len(pick) // 200000 + 1]
        colours = plt.cm.viridis(np.linspace(0, 1, len(pick)))  # colour follows node order
        ax.add_collection(LineCollection(pick, colors=colours, linewidths=1.2))
        ax.scatter(*pick.mean(1).T, c=colours, s=1.5, linewidths=0)  # keeps very short nodes visible
        # Leave out the most extreme 0.1% when choosing the frame.
        boxes.append(np.percentile(seg, [0.2, 99.8], axis=0))
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(title)
        if col == 0:
            ax.set_ylabel(n, fontsize=13)
    low, high = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
    mid, half = (low + high) / 2, 0.54 * max((high - low).max(), 1)
    for row in range(len(names)):  # same scale for every kernel in a column
        axes[row][col].set_xlim(mid[0] - half, mid[0] + half)
        axes[row][col].set_ylim(mid[1] - half, mid[1] + half)
fig.tight_layout()
fig.savefig(out, dpi=110)
print("saved", out)
