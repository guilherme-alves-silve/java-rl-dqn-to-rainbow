"""
Check the games that has flickering (Pong don't has flickering).

pip install ale-py gymnasium matplotlib
or
uv add ale-py gymnasium matplotlib

author: Guilherme Alves Silveira
generated with the help of AI tools
"""
import ale_py
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


def real_frames(game, index, hold, first_action=0):
    """Two consecutive raw frames from a fixed-seed random run."""
    env = gym.make(game, frameskip=1, repeat_action_probability=0.0)
    env.reset(seed=0)
    env.action_space.seed(0)
    frames = [env.unwrapped.ale.getScreenRGB()]
    action = first_action
    for t in range(index + 1):
        if t % hold == 0:
            action = env.action_space.sample()
        env.step(action)
        frames.append(env.unwrapped.ale.getScreenRGB())
    return frames[index], frames[index + 1]


gym.register_envs(ale_py)
rows = [
    (real_frames("ALE/MsPacman-v5", 1144, hold=16),
     ["Ms. Pac-Man t-1: 2 ghosts", "t: the other 2 ghosts", "max: all 4 ghosts"]),
    (real_frames("ALE/SpaceInvaders-v5", 512, hold=8),
     ["Space Invaders t-1: 1 shot", "t: 2 other shots", "max: all 3 shots"]),
    (real_frames("ALE/Asteroids-v5", 153, hold=8),
     ["Asteroids t-1: rocks only", "t: ship and shot only", "max: everything"]),
    (real_frames("PongNoFrameskip-v4", 1100, hold=8),
     ["Pong t-1: no flickering", "t: ball and left paddle moved",
      "max: motion only merged"]),
]
fig, axes = plt.subplots(len(rows), 3, figsize=(12, 21))
for row, ((a, b), titles) in zip(axes, rows):
    for i, (ax, image) in enumerate(zip(row, [a, b, np.maximum(a, b)])):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(titles[i], fontsize=13, color="#2e7d32" if i == 2 else "#1a5fa8")
        ax.axis("off")
fig.suptitle("Flickering\n",
             fontsize=17, fontweight="bold")
fig.tight_layout(h_pad=2)
fig.savefig("graphics/flicker_examples.jpg", dpi=100)
