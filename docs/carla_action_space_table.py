"""
author: Guilherme Alves Silveira
generated with AI tools
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig = plt.figure(figsize=(16, 9.75), dpi=150, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1280); ax.set_ylim(780, 0); ax.axis("off")
K, GR = "#222222", "#666666"
GN = dict(tint="#E8F5E9", edge="#2E7D32", dark="#2E7D32")
OR = dict(tint="#FAEEDA", edge="#EF9F27", dark="#BA7517")
TG = dict(tint="#F1EFE8", edge="#888888", dark="#444444")
BL = dict(tint="#E6F1FB", edge="#378ADD", dark="#185FA5")
MONO = "DejaVu Sans Mono"

def txt(x, y, s, ha="center", w="normal", sz=9.5, c=K, family=None):
    kw = {"family": family} if family else {}
    ax.text(x, y, s, ha=ha, va="center", fontsize=sz, fontweight=w, color=c, zorder=7, **kw)

txt(640, 26, "The action space: BASIC (10 actions) and FINER (49 actions)", w="bold", sz=15)

# ---- left: the BASIC table ----
txt(300, 66, "BASIC — Discrete(10): steer x throttle, plus the brake alone", w="bold", sz=10.5, c=BL["dark"])

rows = [
    (0, "-1", "0.0", "0.0"), (1, "-1", "0.5", "0.0"), (2, "-1", "1.0", "0.0"),
    (3, "0", "0.0", "0.0"), (4, "0", "0.5", "0.0"), (5, "0", "1.0", "0.0"),
    (6, "+1", "0.0", "0.0"), (7, "+1", "0.5", "0.0"), (8, "+1", "1.0", "0.0"),
    (9, "0", "0.0", "0.5"),
]
heads = ["idx", "steer", "throttle", "brake"]
widths = [70, 110, 150, 130]
xs = [60]
for w in widths[:-1]:
    xs.append(xs[-1] + w)
total_w = sum(widths)

x0, y0, rh = 60, 86, 50
ax.add_patch(Rectangle((x0, y0), total_w, rh, fc=BL["tint"], ec=BL["edge"], lw=1.6, zorder=2))
for cx, w, h in zip(xs, widths, heads):
    txt(cx + w / 2, y0 + rh / 2, h, w="bold", sz=9.5, c=BL["dark"])
for r, row in enumerate(rows):
    y = y0 + rh * (r + 1)
    brake = row[3] != "0.0"
    fc = OR["tint"] if brake else "white"
    ax.add_patch(Rectangle((x0, y), total_w, rh, fc=fc, ec="#BBBBBB", lw=1.0, zorder=2))
    for cx, w, v in zip(xs, widths, row):
        txt(cx + w / 2, y + rh / 2, v, sz=9.5, c=K, family=MONO)

# ---- right: the FINER, as two small tables ----
txt(960, 60, "FINER — 7 steer × 7 signed acceleration = 49", w="bold", sz=10.5, c=GN["dark"])

vals = [-1.0, -0.6667, -0.3333, 0.0, 0.3333, 0.6667, 1.0]
lab = ["-1", "-0.67", "-0.33", "0", "0.33", "0.67", "1"]

# acceleration conversion table
ah = ["accel", "throttle", "brake"]
aw = [110, 120, 110]
axs = [700]
for w in aw[:-1]:
    axs.append(axs[-1] + w)
at = sum(aw)
ty, rh = 92, 42
ax.add_patch(Rectangle((700, ty), at, rh, fc=GN["tint"], ec=GN["edge"], lw=1.6, zorder=2))
for cx, w, h in zip(axs, aw, ah):
    txt(cx + w / 2, ty + rh / 2, h, w="bold", sz=9.5, c=GN["dark"])
for r, a in enumerate(vals):
    y = ty + rh * (r + 1)
    col = GN if a > 0 else (OR if a < 0 else TG)
    ax.add_patch(Rectangle((700, y), at, rh, fc=col["tint"], ec=col["edge"], lw=1.0, zorder=2))
    txt(axs[0] + aw[0] / 2, y + rh / 2, lab[r], sz=9.5, c=K, family=MONO)
    txt(axs[1] + aw[1] / 2, y + rh / 2, f"{max(a, 0) + 0.0:.2f}", sz=9.5, c=col["dark"], family=MONO)
    txt(axs[2] + aw[2] / 2, y + rh / 2, f"{max(-a, 0) + 0.0:.2f}", sz=9.5, c=col["dark"], family=MONO)

# steer table
sx, sw = 1080, 140
ax.add_patch(Rectangle((sx, ty), sw, rh, fc=BL["tint"], ec=BL["edge"], lw=1.6, zorder=2))
txt(sx + sw / 2, ty + rh / 2, "steer", w="bold", sz=9.5, c=BL["dark"])
for r, v in enumerate(lab):
    y = ty + rh * (r + 1)
    ax.add_patch(Rectangle((sx, y), sw, rh, fc="white", ec="#BBBBBB", lw=1.0, zorder=2))
    txt(sx + sw / 2, y + rh / 2, v, sz=9.5, c=K, family=MONO)

txt(700 + at / 2, ty + rh * 9 + 26, "the agent picks one row of steer and one of acceleration;", sz=8.8, c=GR)
txt(700 + at / 2, ty + rh * 9 + 44, "index = steerIndex * 7 + accelerationIndex", sz=8.8, c=GR, family=MONO)

txt(640, 762, "the signed acceleration makes throttle and brake mutually exclusive by construction: the agent can never throttle and brake at the same time.", sz=9.2, c=GR)

out = "graphics/carla_action_space.jpg"
fig.savefig(out, format="jpeg", facecolor="white", pil_kwargs={"quality": 95})
print(out)
