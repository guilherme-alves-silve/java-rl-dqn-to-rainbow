"""
author: Guilherme Alves Silveira
generated with AI tools

Matplotlib diagram: how Java calls Python for 64 parallel Atari environments
(Galaxian, AgentCNNRainbowDQNMain, AsyncVectorEnv with spawn).

Simple version: one JVM process (Java agent + embedded CPython parent) and
64 plain-Python worker processes, one per environment.

Style follows the other article diagrams: 16 x 9.75 in at 150 dpi,
1280 x 780 logical canvas, white background, tinted boxes with coloured
edges, DejaVu Sans / DejaVu Sans Mono.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

# --------------------------------------------------------------------------
# Canvas and palette
# --------------------------------------------------------------------------
fig = plt.figure(figsize=(16, 9.75), dpi=150, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1280)
ax.set_ylim(780, 0)
ax.axis("off")

K, GR = "#222222", "#666666"
BL = dict(tint="#E6F1FB", edge="#378ADD", dark="#185FA5", soft="#F5FAFE")
OR = dict(tint="#FAEEDA", edge="#EF9F27", dark="#BA7517", soft="#FFFBF4")
GN = dict(tint="#E8F5E9", edge="#2E7D32", dark="#2E7D32", soft="#F6FBF6")
TG = dict(tint="#F1EFE8", edge="#888888", dark="#444444", soft="#FAF9F5")
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"
DASH = (0, (2.5, 2))


def txt(x, y, s, ha="center", va="center", w="normal", sz=10, c=K,
        family=SANS, z=8, style="normal"):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=sz, fontweight=w,
                   color=c, zorder=z, family=family, fontstyle=style)


def rect(x, y, w, h, fc, ec, lw=1.4, z=2, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                           lw=lw, zorder=z, linestyle=ls))


def arrow(x1, y1, x2, y2, c=K, lw=1.8, ms=14, ls="-", z=5, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=ms, lw=lw, color=c,
                                 linestyle=ls, shrinkA=0, shrinkB=0,
                                 zorder=z))


# --------------------------------------------------------------------------
# Title
# --------------------------------------------------------------------------
txt(640, 27, "How Java calls Python for 64 parallel Atari environments",
    w="bold", sz=17)
txt(640, 50,
    "One JVM process, an embedded Python parent, and 64 spawned Python workers — Galaxian (ALE/Galaxian-v5)",
    sz=9.7, c=GR)

# ==========================================================================
# LEFT PANEL - JVM process
# ==========================================================================
rect(36, 84, 420, 516, BL["soft"], BL["edge"], lw=1.8)
txt(58, 108, "JVM PROCESS", ha="left", w="bold", sz=12.2, c=BL["dark"])
txt(434, 108, "one OS process", ha="right", sz=9.2, c=GR)

# Box A - Java agent
rect(58, 130, 376, 108, BL["tint"], BL["edge"], lw=1.6)
txt(246, 158, "Java agent", w="bold", sz=14.5, c=BL["dark"])
txt(246, 182, "Rainbow DQN · DJL", sz=10.8)
txt(246, 212, "selects 64 actions · stores 64 transitions", sz=10.2, c="#333333")

# A <-> B arrows
arrow(128, 240, 128, 272, K, lw=1.6, ms=12)
arrow(364, 272, 364, 240, K, lw=1.6, ms=12)
txt(139, 256, "env.stepVec(actions)", ha="left", family=MONO, sz=9.0)
txt(353, 256, "batch back", ha="right", family=MONO, sz=9.0)

# Box B - JavaCPP bridge
rect(58, 274, 376, 72, TG["tint"], TG["edge"], lw=1.4)
txt(246, 298, "JavaCPP bridge", w="bold", sz=12.6, c=TG["dark"])
txt(246, 322, "calls CPython in-process (C-API)", sz=10.2)

arrow(246, 348, 246, 380, K, lw=1.6, ms=12)

# Box C - embedded CPython parent
rect(58, 382, 376, 180, OR["tint"], OR["edge"], lw=1.6)
txt(246, 408, "Embedded CPython", w="bold", sz=14.5, c=OR["dark"])
txt(246, 430, "parent interpreter · AsyncVectorEnv", sz=10.5)
bullets_c = [
    "one parent Python inside the JVM",
    "sends 1 action to each worker",
    "gathers the 64 results",
]
for i, line in enumerate(bullets_c):
    txt(152, 466 + i * 26, "•  " + line, ha="left", sz=10.3)

# ==========================================================================
# RIGHT PANEL - 64 Python worker processes
# ==========================================================================
rect(656, 84, 588, 516, GN["soft"], GN["edge"], lw=1.8)
txt(678, 108, "64 PYTHON WORKER PROCESSES", ha="left", w="bold", sz=12.2, c=GN["dark"])
txt(1224, 108, "spawn · one per environment", ha="right", sz=9.2, c=GR)

# 8 x 8 grid = 64 worker processes
TW, TH, GX, GY = 61, 35, 6, 6
X0, Y0 = 685, 136
for i in range(64):
    r, c = divmod(i, 8)
    x = X0 + c * (TW + GX)
    y = Y0 + r * (TH + GY)
    fc = GN["tint"] if r % 2 == 0 else "#F2FAF3"
    rect(x, y, TW, TH, fc, "#4C9A52", lw=0.9, z=3)
    txt(x + TW / 2, y + TH / 2 + 0.5, f"env {i:02d}",
        family=MONO, w="bold", sz=9.3, c="#1B5E20")

cap_y = 496
txt(950, cap_y, "Each worker = one plain Python process running one ALE/Galaxian-v5 environment",
    sz=10.2)
txt(950, cap_y + 24,
    "own interpreter and GIL · no JVM · ≈50–80 MB private RAM each",
    sz=9.4, c=GR)
txt(950, cap_y + 50,
    "ALE/Galaxian-v5 → Grayscale → Resize 84×84 → FrameStack 4",
    family=MONO, sz=8.7, c=GN["dark"])
txt(950, cap_y + 74,
    "4 emulator frames per env step · 64 envs = 256 emulator frames per vector step",
    sz=8.8, c=GR)

# ==========================================================================
# CENTER - communication
# ==========================================================================
txt(556, 390, "64 actions", w="bold", sz=12.5, c=OR["dark"])
txt(556, 407, "pipe.send(('step', a_i))", family=MONO, sz=9.0)
arrow(462, 424, 650, 424, OR["edge"], lw=3.0, ms=19)
txt(556, 441, "one pipe per worker", sz=9.2, c=GR)

# shared memory band
rect(466, 452, 180, 48, GN["tint"], GN["edge"], lw=1.2)
txt(556, 464, "shared memory", w="bold", sz=9.4, c=GN["dark"])
txt(556, 479, "obs batch · 1.72 MiB", family=MONO, sz=8.9)
ax.plot([458, 466], [476, 476], color=GR, lw=1.0, ls=DASH, zorder=1)
ax.plot([646, 655], [476, 476], color=GR, lw=1.0, ls=DASH, zorder=1)

# result arrow
txt(556, 521, "step_wait: 64 results", w="bold", sz=10.8, c=GN["dark"])
arrow(650, 538, 462, 538, GN["edge"], lw=3.0, ms=19)
txt(556, 556, "observations + rewards + flags", sz=9.3)
txt(556, 572, "obs via shared memory, rest via pipes", sz=8.5, c=GR)

# ==========================================================================
# BOTTOM STRIP - one vectorized step
# ==========================================================================
txt(36, 622, "ONE VECTORIZED STEP  =  256 EMULATOR FRAMES", ha="left", w="bold", sz=10.0)
txt(1244, 622, "default 200M frames = 781,250 vector steps", ha="right", sz=9.0, c=GR)

steps = [
    dict(col=BL, tag="1 · JAVA", title="selects 64 actions", sub="one batched forward pass"),
    dict(col=OR, tag="2 · PYTHON PARENT", title="sends 1 action per worker", sub="step_async · 64 pipes"),
    dict(col=GN, tag="3 · 64 WORKERS", title="step in parallel", sub="4 emulator frames each"),
    dict(col=OR, tag="4 · PYTHON PARENT", title="gathers the 64 results", sub="step_wait → batch to Java"),
    dict(col=BL, tag="5 · JAVA", title="stores 64 transitions", sub="then 1 gradient step"),
]
BX, BY, BW, BH, BGAP = 30, 634, 232, 62, 15
for i, st in enumerate(steps):
    x = BX + i * (BW + BGAP)
    col = st["col"]
    rect(x, BY, BW, BH, col["tint"], col["edge"], lw=1.5)
    txt(x + 13, BY + 13, st["tag"], ha="left", w="bold", sz=8.0, c=col["dark"])
    txt(x + 13, BY + 31, st["title"], ha="left", w="bold", sz=10.2)
    txt(x + 13, BY + 48, st["sub"], ha="left", sz=8.7, c=GR)
    if i < 4:
        arrow(x + BW + 1, BY + BH / 2, x + BW + BGAP - 1, BY + BH / 2,
              K, lw=1.5, ms=11)

txt(640, 738,
    "Source: VectorGym.java · Env.java · gymnasium AsyncVectorEnv (context='spawn', shared_memory=True) · "
    "AgentCNNRainbowDQNMain.java",
    sz=8.2, c=GR)

# --------------------------------------------------------------------------
# Save next to this script
# --------------------------------------------------------------------------
out = "graphics/java_python_64_atari_envs.jpg"
fig.savefig(out, format="jpeg", facecolor="white", pil_kwargs={"quality": 95})
print(out)
