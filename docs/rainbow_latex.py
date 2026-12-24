"""
author: Guilherme Alves Silveira
generated with AI tools (some adjustments were made)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["mathtext.fontset"] = "cm"

fig = plt.figure(figsize=(14, 7.8), dpi=170, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1120); ax.set_ylim(625, 0); ax.axis("off")
K, GR = "#222222", "#666666"
AM = dict(tint="#FAEEDA", edge="#EF9F27", dark="#BA7517")
BL = dict(tint="#E6F1FB", edge="#378ADD", dark="#185FA5")
PU = dict(tint="#EEEDFE", edge="#7F77DD", dark="#534AB7")
TG = dict(tint="#F1EFE8", edge="#888888", dark="#444444")

def txt(x, y, s, ha="center", w="normal", sz=9.5, c=K):
    ax.text(x, y, s, ha=ha, va="center", fontsize=sz, fontweight=w, color=c, zorder=7)
def arr(p, q, c=K, lw=1.5):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color=c, lw=lw, shrinkA=0, shrinkB=0), zorder=5)
def box(x, y, w, h, col, title, lines=(), lw=1.8, gap=14.5):
    ax.add_patch(Rectangle((x, y), w, h, fc=col["tint"], ec=col["edge"], lw=lw, zorder=2))
    n = 1 + len(lines)
    y0 = y + h / 2 - (n - 1) * gap / 2
    txt(x + w / 2, y0, title, w="bold", sz=9.5, c=col["dark"])
    for i, s in enumerate(lines):
        txt(x + w / 2, y0 + (i + 1) * gap, s, sz=8.5, c=GR)

txt(560, 22, "Rainbow DQN agent (CNN) for Atari Galaxian", w="bold", sz=14)

# data path
top = [
    (30, AM, "1  Environments", ["64 async ALE/Galaxian-v5", "frame skip 4"]),
    (305, AM, "2  Wrappers", ["Grayscale \u2192 Resize 84\u00d784", "FrameStack 4 \u2192 (4, 84, 84)"]),
    (580, AM, "3  Replay buffer", ["NEnvReplayBuffer: 64 envs \u00d7", "NStepPrioritizedReplayBuffer",
                                  r"$n = 3,\ \alpha = 0.2$, 1M transitions"]),
    (855, AM, "4  Sample batch", [r"256 transitions, PER $\beta = 0.6$", r"$(s,\ a,\ R^{(n)},\ s',\ \mathrm{done})$"]),
]
for i, (x, col, t, ls) in enumerate(top):
    box(x, 58, 235, 92, col, t, ls)
    if i < 3:
        arr((x + 235, 104), (x + 275, 104))
ax.plot([972, 972, 95], [150, 232, 232], color=K, lw=1.5, zorder=2)
arr((95, 232), (95, 266))
txt(560, 222, r"$s$ goes to the online network; $s'$ goes to the target network", sz=9, c=GR)
txt(120, 252, "Online network (RainbowQNetworkCNN)", ha="left", w="bold", sz=10.5)

# row 1
r1 = [
    (AM, "Input", ["(B, 4, 84, 84)", "stacked gray frames"]),
    (BL, "Conv 32, k8, s4", ["ReLU", "\u2192 (32, 20, 20)"]),
    (BL, "Conv 64, k4, s2", ["ReLU", "\u2192 (64, 9, 9)"]),
    (BL, "Conv 64, k3, s1", ["ReLU", "\u2192 (64, 7, 7)"]),
    (BL, "Flatten", ["ReLU", "\u2192 (B, 3136)"]),
    (PU, "NoisyLinear 512", ["ReLU"]),
    (PU, "NoisyLinear 128", ["ReLU", "\u2192 (B, 128)"]),
]
for i, (col, t, ls) in enumerate(r1):
    x = 30 + i * 154
    box(x, 270, 130, 70, col, t, ls)
    if i < 6:
        arr((x + 130, 305), (x + 154, 305))

# fork into heads
ax.plot([1019, 1019, 1102, 1102], [340, 356, 356, 442], color=K, lw=1.5, zorder=2)
arr((1102, 392), (1092, 392)); arr((1102, 442), (1092, 442))
box(955, 372, 135, 42, PU, "Value head", ["NoisyLinear 51 \u2192 (B, 51)"])
box(955, 422, 135, 42, PU, "Advantage head", ["NoisyLinear 306 \u2192 (B, 306)"])

# row 2 (right to left)
box(790, 382, 135, 70, PU, "Dueling (MEAN)", [r"$V + A - \mathrm{mean}(A)$", "reshape (B, 6, 51)"])
arr((955, 393), (927, 408)); arr((955, 443), (927, 426))
box(625, 382, 135, 70, PU, "Softmax (atoms)", [r"$p(s,\ a)$", "(B, 6, 51)"])
arr((790, 417), (762, 417))
box(460, 382, 135, 70, PU, r"$\mathbfit{Q}(s,\ a) = \sum_i z_i\, p_i$", ["(B, 6)", "greedy action"])
arr((625, 417), (597, 417))

# support panel
ax.add_patch(Rectangle((30, 372), 400, 92, fc="white", ec=PU["edge"], lw=1.4, ls="--", zorder=2))
txt(230, 387, r"Support $z$ (fixed)", w="bold", sz=9.5, c=PU["dark"])
for i in range(51):
    xx = 55 + i * 7.0
    ax.plot([xx, xx], [405, 413 if i % 5 else 419], color=PU["edge"], lw=1.1, zorder=3)
ax.plot([55, 405], [412, 412], color=PU["edge"], lw=1.2, zorder=3)
txt(55, 432, r"$-200$", sz=8.5, c=GR); txt(230, 432, r"$0$", sz=8.5, c=GR); txt(405, 432, r"$+200$", sz=8.5, c=GR)
txt(230, 452, r"51 atoms, $\Delta z = 8$", sz=8.5, c=GR)
arr((430, 417), (458, 417), c=PU["edge"])

# learning step
txt(30, 490, "Learning step", ha="left", w="bold", sz=10.5)
box(30, 515, 160, 76, TG, "Target network", ["frozen copy of online", "synced every 500", "gradient steps"])
arr((190, 553), (213, 553))
box(215, 515, 315, 76, PU, "CategoricalBellmanProjection",
    [r"$p(s',\ a)$ from the target net, (B, 1, 51)",
     r"$\mathcal{T}z = r + \gamma z\,(1 - \mathrm{done})$, clamp $[-200,\ 200]$",
     r"split mass to $\lfloor b \rfloor$ and $\lceil b \rceil \rightarrow m$ (B, 1, 51)"], gap=16)
arr((530, 553), (558, 553))
box(560, 515, 240, 76, PU, "CategoricalNLLPERLoss", [r"$-\sum m \cdot \log p(s,\ a)$", "weighted by PER importance weights"], gap=16)
arr((692, 452), (692, 513), c=PU["edge"])
txt(700, 488, r"$\log p(s,\ a)$ of the taken action", ha="left", sz=8.5, c=GR)
arr((800, 553), (828, 553))
box(830, 515, 260, 76, TG, "Update", [r"backprop, lr $= 10^{-4}$", "new priorities \u2192 replay buffer"])

txt(560, 610, r"$\gamma = 0.99$  \u00b7  $n$-step 3  \u00b7  batch 256  \u00b7  64 envs  \u00b7  200M frames  \u00b7  51 atoms, $v_{\min}/v_{\max} = \pm 200$  \u00b7  dueling MEAN"
    .replace(r"\u00b7", "\u00b7"), sz=9, c=GR)
fig.savefig("graphics/rainbow_agent_architecture.jpg", format="jpeg", facecolor="white", pil_kwargs={"quality": 95})
