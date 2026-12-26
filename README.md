# Implementation of Rainbow-DQN (and it's derivatives) in Java

**Reinforcement learning in Java, from the environment to the gradient update.** DQN and its
six successors — up to the full **Rainbow** — are trained from Java against
[Gymnasium](https://gymnasium.farama.org/) environments: the tensors are handled by
[DJL](https://djl.ai/), the Python side is reached through
[JavaCPP](https://github.com/bytedeco/javacpp-presets) and an embedded CPython, and
[CARLA](https://carla.org/) is supported as a driving environment.

- **16 agents** — DQN → Double → PER → Dueling → n-Step → Noisy Nets → C51 → Rainbow,
  on LunarLander, Pong, Galaxian and CARLA.
- **One command** — a Docker image with the JDK, the Python environment, the Maven
  repository and the CUDA runtime baked in: `docker compose run --rm train-cpu`.
- **CPU or GPU** — the same code trains on both, and the CPU path is covered by the
  test suite.
- **842 tests** — including a memory-leak test that samples the DJL managers during the
  training, and a container test that drives a real Stable Retro environment inside Linux.

> **Neural Palace** is the project behind the diagrams and the articles of this
> repository: [neuralpalace.substack.com](https://neuralpalace.substack.com) —
> *Video Games and Reinforcement Learning*, *How to Never Forget Deep Q-Networks* and
> *Building the Core for the Autonomous Car*.

![Neural Palace — reinforcement learning in Java, from Gymnasium to CARLA](docs/explanations/general/header_neural_palace.jpg)

## My articles
- [Connecting Java Reinforcement Learning to Python Gymnasium (JavaPRO)](https://javapro.io/2026/07/29/connecting-java-reinforcement-learning-to-python-gymnasium/)
  - [Substack](https://guilhermealvessilveira.substack.com/p/connecting-java-reinforcement-learning)
- [Building the Core for the Autonomous Car (JavaPRO)](https://javapro.io/2026/09/08/building-the-core-for-the-autonomous-car/)
  - [Substack](https://neuralpalace.substack.com/p/building-the-core-for-the-autonomous)
- [Waiting for approval - Driving an Autonomous Car in the CARLA Simulator and Other Games (JavaPRO)]()
  - [Substack](https://neuralpalace.substack.com/p/driving-the-autonomous-car-in-carla-simulator)
- [How to Never Forget Deep Q-Networks: Memory Palaces Meet Reinforcement Learning](https://neuralpalace.substack.com/p/how-to-never-forget-deep-q-networks)

## Codes and books used as reference

- [Rainbow is All you need](https://github.com/Curt-Park/rainbow-is-all-you-need/)
  - Main author: Jinwoo Park (Curt)
- [DQN Adventure: from Zero to State of the Art](https://github.com/higgsfield/RL-Adventure/)
  - Main author: Yerzat Dulat (higgsfield)
- [Deep Reinforcement Learning Hands-On, 3rd Edition](https://www.packtpub.com/en-us/product/deep-reinforcement-learning-hands-on-9781835882719)
  - Main author: Maxim Lapan
  - [Github](https://github.com/PacktPublishing/Deep-Reinforcement-Learning-Hands-On-Third-Edition/tree/main/Chapter08)
- [Modern Computer Vision with PyTorch, 2nd Edition](https://www.packtpub.com/en-us/product/modern-computer-vision-with-pytorch-9781803240930)
  - Main authors: V Kishore Ayyadevara, Yeshwanth Reddy
  - [Github](https://github.com/PacktPublishing/Modern-Computer-Vision-with-PyTorch-2E/blob/main/Chapter14/)

## Overview

This project bridges the Java ecosystem and Python's [Gymnasium](https://gymnasium.farama.org/index.html) library to enable Reinforcement Learning training from Java. The core motivation is testability: CARLA is a large and complex simulation environment, so simpler environments like CartPole and Mountain Car are used to validate the integration and shorten feedback cycles.

The series progresses in three articles:

**Part 1** — Gymnasium integration via JavaCPP

**Part 2** — Incremental algorithm upgrades from DQN to full Rainbow DQN
- [x] DQN
- [x] Double DQN
- [x] PER
- [x] Dueling DQN
- [x] n-Step
- [x] Noisy Networks
- [x] C51
- [x] Rainbow

Agent DQN execution:
![Lunar Lander agent demo Java](docs/lunar_lander_agent_demo_java.gif)

**Part 3** — CARLA autonomous driving integration with Rainbow DQN

### Related articles:
- [Video Games and Reinforcement Learning](https://guilhermealvessilveira.substack.com/p/video-games-and-reinforcement-learning)
- [How to Never Forget Deep Q-Networks: Memory Palaces Meet Reinforcement Learning](https://guilhermealvessilveira.substack.com/p/how-to-never-forget-deep-q-networks)

### Related courses and projects:
- [Rainbow is all you need](https://github.com/Curt-Park/rainbow-is-all-you-need)
- [Advanced Reinforcement Learning in Python: cutting-edge DQNs](https://www.udemy.com/course/advanced-deep-qnetworks)
- [CARLA JavaCPP integration](https://github.com/guilherme-alves-silve/carla-simulator-javacpp) — the JavaCPP bindings of CARLA used by the Part 3, published on the Maven Central

### Related Papers (same as "Rainbow is all you need" project)

01. [V. Mnih et al., "Human-level control through deep reinforcement learning." Nature, 518 (7540):529–533, 2015.](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf)
02. [van Hasselt et al., "Deep Reinforcement Learning with Double Q-learning." arXiv preprint arXiv:1509.06461, 2015.](https://arxiv.org/pdf/1509.06461.pdf)
03. [T. Schaul et al., "Prioritized Experience Replay." arXiv preprint arXiv:1511.05952, 2015.](https://arxiv.org/pdf/1511.05952.pdf)
04. [Z. Wang et al., "Dueling Network Architectures for Deep Reinforcement Learning." arXiv preprint arXiv:1511.06581, 2015.](https://arxiv.org/pdf/1511.06581.pdf)
05. [M. Fortunato et al., "Noisy Networks for Exploration." arXiv preprint arXiv:1706.10295, 2017.](https://arxiv.org/pdf/1706.10295.pdf)
06. [M. G. Bellemare et al., "A Distributional Perspective on Reinforcement Learning." arXiv preprint arXiv:1707.06887, 2017.](https://arxiv.org/pdf/1707.06887.pdf)
07. [R. S. Sutton, "Learning to predict by the methods of temporal differences." Machine learning, 3(1):9–44, 1988.](http://incompleteideas.net/papers/sutton-88-with-erratum.pdf)
08. [M. Hessel et al., "Rainbow: Combining Improvements in Deep Reinforcement Learning." arXiv preprint arXiv:1710.02298, 2017.](https://arxiv.org/pdf/1710.02298.pdf)

## Technologies

- [Java 25+](https://openjdk.org/)
- [Python 3.12+](https://www.python.org/)
- [Gymnasium](https://gymnasium.farama.org/index.html) — game environments for reinforcement learning
- [JavaCPP](https://github.com/bytedeco/javacpp-presets) — Java↔Python communication via CPython API
- [DJL (Deep Java Library)](https://djl.ai/) — tensor management and deep learning utilities
- [uv](https://github.com/astral-sh/uv) — Python version and virtual environment management

## Running with Docker

Training, evaluation, the unit tests and the Stable Retro integration tests all run inside
a **single image**, so the only requirement is a Docker daemon (Docker Desktop or Docker
Engine). The image carries the environment (JDK, Python, the Python packages with the
compiled Stable Retro core and the Maven dependencies); the code is **not** baked in.

```bash
# build the image (once)
docker build -f docker/Dockerfile -t java-rl-dqn-to-rainbow:latest .

# the unit tests
docker compose -f docker/docker-compose.yml run --rm test

# the stable-retro integration tests
docker compose -f docker/docker-compose.yml run --rm test-retro

# training on the GPU (needs the NVIDIA Container Toolkit)
docker compose -f docker/docker-compose.yml --profile gpu run --rm train-gpu

# training on the CPU
docker compose -f docker/docker-compose.yml run --rm train-cpu
```

> The paths inside `docker/docker-compose.yml` are relative to `docker/`, which is why the
> project root is mounted as `..:/build`.

### The Stable Retro integration test

`StableRetroContainerTest` runs the integration tests **inside a Linux container**, because
the `stable_retro` Python package has a compiled C++ core that only ships manylinux wheels.

```bash
mvn test -Dtest=StableRetroContainerTest
```

What it does:

1. builds the image when it is missing locally (the `docker` CLI is used for that);
2. copies `pom.xml` and `src/` into the container — the sources are **copied**, not
   bind-mounted, so the test does not depend on the Docker Desktop file sharing and the
   host never sees the Linux build output;
3. runs `mvn -o test -Dtest=StableRetroEnvIT` inside the container (offline first, with
   an online retry when the image is older than the `pom.xml`);
4. copies the Surefire report back and asserts that the 2 integration tests ran and were
   **not** skipped.

The test is **skipped** when there is no Docker daemon, and it can be skipped explicitly
with `-DskipContainerTests=true`.

> The image is only built when it is **missing**. After changing `docker/Dockerfile` (or the
> dependencies of the `pom.xml`), rebuild it by hand:
>
> ```bash
> docker build -f docker/Dockerfile -t java-rl-dqn-to-rainbow:latest .
> ```

The game used by the integration tests is `Airstriker-Genesis-v0`: it is the only Stable
Retro game whose ROM is redistributed inside the `stable_retro` wheel itself (as
`data/stable/Airstriker-Genesis-v0/rom.md`). Every other game needs a ROM file that you
own, which would make the test impossible to run on a fresh machine.

## Training and running the agents

Every agent is a `main` class that **trains**, **saves** the model and then **runs** one
evaluation episode. The `exec` goal launches them:

```bash
mvn compile exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentDQNMain
```

> **Prerequisite**: the embedded CPython needs the `site-packages` of the virtualenv
> that carries `gymnasium` (see [Python Environment Setup](#python-environment-setup)):
>
> ```powershell
> $env:JAVA_RL_SITE_PACKAGES = "C:\path\to\java-rl-dqn-to-rainbow\gymnasium\venv\Lib\site-packages"
> ```
>
> ```bash
> export JAVA_RL_SITE_PACKAGES=/path/to/java-rl-dqn-to-rainbow/gymnasium/venv/lib/python3.12/site-packages
> ```

> The `exec` goal runs in the **same JVM as Maven**, so the `-D` parameters below are read
> by the agent as plain system properties.

> **PowerShell**: quote every `-D` argument whose name contains a dot. PowerShell splits
> `-Dexec.mainClass=Foo` into `-Dexec` and `.mainClass=Foo` before Maven ever sees it:
>
> ```powershell
> mvn compile exec:java "-Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentDQNMain" "-Dagent.framesLimit=50000"
> ```
>
> In `bash` (and in `cmd`) the quotes are optional.

### The agents

| Main class | Environment | Algorithm (folder under `output_models/`) |
|---|---|---|
| `br.com.guialves.rflr.execs.base.AgentDQNMain` | `LunarLander-v3` | `dqn` |
| `br.com.guialves.rflr.execs.base.AgentDDQNMain` | `LunarLander-v3` | `ddqn` |
| `br.com.guialves.rflr.execs.base.AgentDQNPERMain` | `LunarLander-v3` | `dqnper` |
| `br.com.guialves.rflr.execs.base.AgentDuelingDQNMain` | `LunarLander-v3` | `dueling_dqn` |
| `br.com.guialves.rflr.execs.base.AgentNStepDQNMain` | `LunarLander-v3` | `nstep_dqn` |
| `br.com.guialves.rflr.execs.base.AgentNoisyNetDQNMain` | `LunarLander-v3` | `noisy_nets_dqn` |
| `br.com.guialves.rflr.execs.base.AgentNoisyDuelingNetDDQNMain` | `LunarLander-v3` | `noisy_dueling_nets_ddqn` |
| `br.com.guialves.rflr.execs.base.AgentC51DQNMain` | `LunarLander-v3` | `c51_dqn` |
| `br.com.guialves.rflr.execs.base.AgentC51NoisyNetDQNMain` | `LunarLander-v3` | `c51_noisy_net_dqn` |
| `br.com.guialves.rflr.execs.base.AgentC51NoisyNetDQNPERMain` | `LunarLander-v3` | `c51_noisy_net_dqnper` |
| `br.com.guialves.rflr.execs.base.AgentC51RReLUDQNMain` | `LunarLander-v3` | `c51_rrelu_dqn` |
| `br.com.guialves.rflr.execs.base.AgentRainbowDQNMain` | `LunarLander-v3` | `rainbow_dqn` |
| `br.com.guialves.rflr.execs.games.atari.AgentCNNDQNMain` | `PongNoFrameskip-v4` | `pong_cnn_dqn` |
| `br.com.guialves.rflr.execs.games.atari.AgentCNNRainbowDQNMain` | `ALE/Galaxian-v5` | `galaxian_rainbow_cnn_dqn` |
| `br.com.guialves.rflr.execs.carla.CarlaRainbowDQNMain` | `CarlaEnv` | `carla_rainbow_dqn` |
| `br.com.guialves.rflr.execs.carla.CarlaFinerRainbowDQNMain` | `CarlaEnv` | `carla_rainbow_dqn_finer` |

### How an agent works

The DQN agent (Atari Pong, CNN) end to end: the environment, the preprocessing wrappers,
the replay buffer, the mini-batch, the online and the target networks, and the learning
step.

![DQN agent (CNN) for Atari Pong](docs/explanations/general/dqn_agent_architecture.jpg)

The same for the headline agent of the project — the full Rainbow, with 64 environments,
n-step, PER, C51, dueling and noisy nets:

![Rainbow DQN agent (CNN) for Atari Galaxian](docs/explanations/general/rainbow_agent_architecture.jpg)

And the network of the CNN agents, with the shape of every tensor:

![The CNN of the agents: convolution stack, flatten and linear layers](docs/explanations/general/explanation_cnn_neuralnets_java.jpg)

A full Rainbow run on Galaxian (the headline agent of the project):

```bash
mvn compile exec:java \
  -Dexec.mainClass=br.com.guialves.rflr.execs.games.atari.AgentCNNRainbowDQNMain \
  -Dagent.framesLimit=20000000 \
  -Dagent.bufferCapacity=500000 \
  -Dagent.numberOfEnvs=16 \
  -Dagent.saveModel=true \
  -Dagent.records=true
```

### Parameters (`-Dname=value`)

| Parameter | Type | Default | What it does |
|---|---|---|---|
| `agent.framesLimit` | int | `300000` (LunarLander), `50000000` (Pong CNN DQN), `200000000` (Galaxian Rainbow), `2000000` (CARLA) | training budget, in **emulator frames** |
| `agent.bufferCapacity` | int | `30000` (LunarLander), `100000` (Pong CNN DQN), `1000000` (Galaxian Rainbow), `50000` (CARLA) | number of transitions kept in the replay buffer |
| `agent.batchSize` | int | `64` (CARLA) | size of the mini-batch of the gradient step |
| `agent.numberOfEnvs` | int | `64` (Galaxian Rainbow) | number of environments stepped in lockstep (vectorized flow) |
| `agent.maxTries` | int | `1` | number of evaluation episodes played after the training |
| `agent.saveModel` | boolean | `true` | saves the model after the training |
| `agent.renderRun` | boolean | `true` (`false` for CARLA) | renders the evaluation episode on screen |
| `agent.records` | boolean | `true` | records the video and the statistics of the episodes |
| `agent.debugMemoryLeak` | boolean | `true` (`false` for Atari and CARLA) | runs the native memory leak checker |
| `agent.saveConfig` | boolean | `true` | writes `docs/training_results/<algorithm>/<runner>.txt` |
| `agent.showAllMetrics` | boolean | `true` | writes the graphs of the metrics (HTML in `testoutput/`) and opens them in a browser |
| `agent.duelingType` | `MEAN` \| `MAX` | `MEAN` | how the dueling network aggregates the two streams |

> Frame counting differs per environment: LunarLander and CARLA take one step per frame;
> Pong's `framesLimit` is **emulator frames ÷ 4** (200M emulator frames → `50000000`, 40M →
> `10000000`, see `AgentCNNDQNMain.java`); Galaxian's `framesLimit` is **emulator frames**
> directly (`200000000` by default; divided by `FRAMES_SKIP` (4) and by `numberOfEnvs` in the
> vectorized loop, `AgentCNNRainbowDQNMain.java:92-96`).

Real examples:

```bash
# a quick smoke run: 50k frames instead of 300k, 5 evaluation episodes, no video
mvn compile exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentRainbowDQNMain \
  -Dagent.framesLimit=50000 \
  -Dagent.maxTries=5 \
  -Dagent.records=false \
  -Dagent.renderRun=false

# a long run on the GPU with a bigger replay buffer, and no model saved at the end
mvn compile exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.games.atari.AgentCNNRainbowDQNMain \
  -Dagent.framesLimit=200000000 \
  -Dagent.bufferCapacity=2000000 \
  -Dagent.numberOfEnvs=64 \
  -Dagent.saveModel=false

# the dueling network with the MAX aggregation instead of MEAN
mvn compile exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentDuelingDQNMain \
  -Dagent.duelingType=MAX
```

### RAM requirements by environment

The replay buffers live in **CPU RAM**, not GPU VRAM, and are the dominant memory cost in
the Atari and CARLA environments. Every transition stores **two observations** (current and
next state), so the buffer cost is `capacity × 2 × observation bytes`. The numbers below
assume one training run per machine and count the buffer's tensor data only; the OS, JVM
heap, native PyTorch/CUDA, embedded CPython and — for Galaxian and CARLA — their extra
processes must fit in the remaining RAM. GPU VRAM is a separate requirement.

**Minimum practical RAM**

| Environment | Minimum practical RAM | Shipped default fits on | What the code demands |
|---|---|---|---|
| LunarLander-v3 | 8 GB | 8 GB (any tier) | 64 B per transition: the default 30,000 buffer costs ≈0.002 GB; even 1,000,000 would be ≈0.06 GB. RAM is never the constraint. |
| Pong | 8 GB tuned | 16 GB | 56,448 B per transition: the default 100,000 buffer costs ≈5.64 GB (5.26 GiB). On 8 GB use 50,000 transitions (≈2.82 GB) and the reduced 40M-frame budget (`-Dagent.bufferCapacity=50000 -Dagent.framesLimit=10000000`). |
| Galaxian | 16 GB for the standard 64-env setup; 8 GB only tuned | 96 GB+ (not recommended on 64 GB) | 56,448 B per transition: the default 1,000,000 buffer costs ≈56.45 GB (52.57 GiB) plus ≈3–5 GiB for 64 async Python workers. On 8 GB use 16 envs, a 32,768 buffer and 40M frames (`-Dagent.numberOfEnvs=16 -Dagent.bufferCapacity=32768 -Dagent.framesLimit=40000000`). `bufferCapacity` must be divisible by `numberOfEnvs`. |
| CARLA | 8 GB only as a tight pilot; 16 GB is the realistic minimum | 64 GB comfortably; 32 GB only dedicated with `Town01_Opt` | 426,016 B per transition (`float32`; the `uint8` layout is not implemented): the default 50,000 buffer costs ≈21.30 GB (19.84 GiB) plus the Unreal server (`Town10HD_Opt` adds ≈3.5 GB). On 8 GB use `Town01_Opt`, a 4,000 buffer and pilot with 100k–250k frames first; on 16 GB, 20,000 transitions on a dedicated machine. |

**Maximum safe `bufferCapacity` and frame budget by RAM tier**

These maxima leave room for memory that is already in use. Values marked **†** sit below
the environment's default buffer (LunarLander 30,000 · Pong 100,000 · Galaxian 1,000,000 ·
CARLA 50,000): a smaller replay buffer keeps fewer and less diverse transitions, so sample
efficiency and final performance can degrade. Prefer the largest safe capacity your RAM
allows.

| Environment | 8 GB RAM | 16 GB RAM | 32 GB RAM | 64 GB RAM |
|---|---|---|---|---|
| **LunarLander-v3** | 300,000 · 0.019 GB · 300,000 frames | 300,000 · 0.019 GB · 300,000 frames | 300,000 · 0.019 GB · 300,000 frames | 300,000 · 0.019 GB · 300,000 frames |
| **Pong** | 50,000 † · 2.82 GB · 40M emulator frames | 150,000 · 8.47 GB · 200M emulator frames | 400,000 · 22.58 GB · 200M emulator frames | 900,000 · 50.80 GB · 200M emulator frames |
| **Galaxian** | 32,768 † · 1.85 GB · 40M frames · 16 envs (2,048/env) | 102,400 † · 5.78 GB · 200M frames · 64 envs (1,600/env) | 327,680 † · 18.50 GB · 200M frames · 64 envs (5,120/env) | 800,000 † · 45.16 GB · 200M frames · 64 envs (12,500/env) |
| **CARLA** | 4,000 † · 1.70 GB · 2,000,000 frames · `Town01_Opt` only | 20,000 † · 8.52 GB · 2,000,000 frames · `Town01_Opt`, dedicated machine | 50,000 · 21.30 GB · 2,000,000 frames · `Town01_Opt` (`Town10HD_Opt` +3.5 GB server) | 100,000 · 42.60 GB · 2,000,000 frames · `Town10HD_Opt` |

- **LunarLander-v3** — the cell shows 300,000 because the whole 300,000-frame default run
  fits (≈0.019 GB of tensors); the shipped default is 30,000 and already solves the task.
  Any capacity up to 300,000 is safe.
- **Frame counters** — LunarLander `framesLimit` = environment steps (`300000`); Pong
  `framesLimit` = emulator frames ÷ 4 (200M → `50000000`, 40M → `10000000`); Galaxian
  `framesLimit` = emulator frames (`200000000`; `40000000` on 8 GB; 16 envs on 8 GB, 64 on
  the higher tiers); CARLA frames are 50 ms simulation ticks (2,000,000 frames ≈ 27.8 h of
  simulated driving).
- **Memory details** — buffer RAM is decimal GB (1 GB = 10⁹ B) of tensor data only; PER
  trees, n-step deques and Java objects add a few percent. `-Xmx` sets only the JVM heap
  (`MAVEN_OPTS`, not `JAVA_OPTS`); the replay buffer is native CPU memory outside it.
- **† Below the default** — Pong at 8 GB, Galaxian at every tier and CARLA at 8 and 16 GB.

### The command line of the agents

The options of the agents are passed with `-Dexec.args` (the `exec` goal splits the value
in arguments, like a shell would):

```bash
mvn compile exec:java \
  -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentDQNMain \
  -Dexec.args="--help"
```

```
Usage: AgentDQNMain [options]

Options:
  --load-model <prefix>, -l <prefix>   Load a trained model whose file name
                                        starts with <prefix> from
                                        ./output_models/<algorithm>/ and only
                                        run evaluation (no training, no saving).
  --help, -h                           Show this help message.
```

Without options the agent trains a new model, saves it and runs one evaluation episode.

### Running a model that was already trained

Every training saves the model in `./output_models/<algorithm>/` with the name
`<environment>_<timestamp>_<algorithm>-0000.params`:

```
output_models/
└── rainbow_dqn/
    └── LunarLander-v3_1787202869783_rainbow_dqn-0000.params
```

Add `--load-model <prefix>` (or `-l`) and the agent **skips the training**, loads the
model and only plays the evaluation episodes:

```bash
mvn compile exec:java \
  -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentRainbowDQNMain \
  -Dexec.args="--load-model LunarLander-v3_1787202869783_rainbow_dqn"
```

Without the epoch, DJL loads the highest one found in the folder. To pin a specific
epoch, add it to the name: `--load-model LunarLander-v3_1787202869783_rainbow_dqn-0000`.

The evaluation plays **one** episode by default; `-Dagent.maxTries` changes that:

```bash
mvn compile exec:java \
  -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentRainbowDQNMain \
  -Dexec.args="--load-model LunarLander-v3_1787202869783_rainbow_dqn" \
  -Dagent.maxTries=10 \
  -Dagent.renderRun=false
```

> **Do not** pass the `-0000.params` suffix: the argument is the *name* of the model,
> not the file. The CLI rejects it with *"Pass only the name of the model, remove the
> `-NUMBERS.params`"*.

### Loading a model from an absolute path

The prefix also accepts an absolute path, so a model can be loaded from any folder of
the disk (the folder of the run is then irrelevant):

```bash
# Linux / macOS
mvn compile exec:java \
  -Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentRainbowDQNMain \
  -Dexec.args="--load-model /home/user/models/rainbow/LunarLander-v3_1787202869783_rainbow_dqn"
```

> **Quote the path when it contains spaces.** The value of `-Dexec.args` is split into
> several arguments, so `\path\to\models\...` would arrive at the agent
> as two arguments and be rejected with *"Unknown argument: Alves\models\..."*. Put the
> path between single quotes, **inside** the value of `-Dexec.args`:
>
> ```powershell
> mvn compile exec:java `
>   "-Dexec.mainClass=br.com.guialves.rflr.execs.base.AgentRainbowDQNMain" `
>   "-Dexec.args=--load-model 'C:\path\to\models\LunarLander-v3_1787202869783_rainbow_dqn'"
> ```
>
> In `bash`, the same command works with the double quotes of the `-Dexec.args` value
> alone, as long as the path itself has no space.

The three accepted shapes are:

| What is passed | Folder used | Epoch loaded |
|---|---|---|
| `LunarLander-v3_1787202869783_rainbow_dqn` | `./output_models/<algorithm>/` | the highest one |
| `LunarLander-v3_1787202869783_rainbow_dqn-0000` | `./output_models/<algorithm>/` | `0000` |
| `/abs/path/LunarLander-v3_1787202869783_rainbow_dqn` | `/abs/path` | the highest one |

The same from the IDE (IntelliJ), with the model loaded from an absolute path and the
parameters of the agent in the VM options:

![IntelliJ run configuration: --load-model with an absolute path](docs/explanations/general/example_idea_part_2.jpg)

### Training inside Docker

The compose file wraps the same commands. The agent is selected with the `MAIN_CLASS`
environment variable, the parameters of the agent with `JAVA_OPTS`, and the options of the
JVM (the heap, the collector) with `MAVEN_OPTS`:

```yaml
    environment:
      MAIN_CLASS: br.com.guialves.rflr.execs.games.atari.AgentCNNRainbowDQNMain
      MAVEN_OPTS: -Xmx24g -XX:+UseParallelGC
      JAVA_OPTS: >-
        -Dagent.framesLimit=2000000
        -Dagent.bufferCapacity=500000
        -Dagent.numberOfEnvs=4
        -Dagent.maxTries=1
        -Dagent.saveModel=true
        -Dagent.records=true
```

> `-Xmx...` goes to **`MAVEN_OPTS`**, not to `JAVA_OPTS`: Maven does not accept `-Xmx` on
> its command line (it reads it as `-X`, the debug flag, followed by a bogus lifecycle
> phase) and it drops every `-D` that comes after it.

```bash
# 2M frames on the GPU
docker compose -f docker/docker-compose.yml --profile gpu run --rm train-gpu

# the same, on the CPU, with a smaller budget
docker compose -f docker/docker-compose.yml run --rm train-cpu
```

To change the parameters, edit the environment of the service in
`docker/docker-compose.yml`, or override it on the command line:

```bash
docker compose -f docker/docker-compose.yml run --rm \
  -e JAVA_OPTS="-Dagent.framesLimit=500000 -Dagent.maxTries=3" \
  -e MAVEN_OPTS="-Xmx8g" \
  train-cpu
```

> **The training runs on the CPU and on the GPU.** Two details of a headless machine (a
> container, a CI runner) are handled by the project:
>
> - the render window is only created when the episode is rendered, so
>   `-Dagent.renderRun=false` works without a display;
> - the graphs of the metrics are written as HTML and the browser is optional: when there
>   is none, the training only prints a warning.
>
> The `train-gpu` service asks for the GPU with `gpus: all`. The container needs the
> NVIDIA device nodes (`/dev/nvidia*`): with Docker Desktop on WSL2 only `/dev/dxg` is
> exposed, DJL then reports `GPU count: 0` and the training runs on the CPU (it works,
> but it is much slower). On a Linux host with the NVIDIA Container Toolkit the devices
> are exposed and the training runs on the GPU.

## Integration Design

### Why JavaCPP over Alternatives

Two main integration paths were evaluated:

- **ZeroMQ / Py4J** — Py4J uses a gateway (broker) translating calls between languages; the strict Request→Response ordering of ZeroMQ's socket protocol is fragile and hard to recover from ordering violations.
- **FFM API (Foreign Function and Memory API)** — Requires creating a C-API layer first, then generating bindings via `jextract` for any non-pure-C library.

**JavaCPP** was chosen because it ships a prebuilt [CPython preset](https://github.com/bytedeco/javacpp-presets/tree/master/cpython) and integrates directly with C++ code, making it a natural fit for future CARLA integration as well.

### Embedded Python Lifecycle

The embedded CPython interpreter is initialized once with `Py_Initialize()` and intentionally never finalized with `Py_FinalizeEx()`, because calling it once external modules like NumPy or PyGame have been loaded reliably causes a segmentation fault.

All multi-threaded access to Python objects must be protected with `PyGILState_Ensure()` / `PyGILState_Release()` (wrapped in the `insideGil()` helper), otherwise concurrent reference count mutations can cause double-free crashes and JVM crashes.

### Python Memory Management Reference

The CPython API distinguishes three reference ownership semantics — these must be respected to avoid segfaults:

**New references** (caller owns, must decrement):
`PyObject_CallObject`, `PyObject_Call`, `PyObject_GetAttrString`, `PyImport_AddModule`, `PyUnicode_FromString`, `PyLong_FromLong`, `PyFloat_FromDouble`, `PyBool_FromLong`, `PyBytes_FromStringAndSize`, `PyByteArray_FromStringAndSize`, `PyDict_New`, `PyTuple_New`, `PyList_New`, `PyObject_Str`, `PyUnicode_AsUTF8String`, `PyDict_Items`

**Borrowed references** (do NOT decrement):
`PyTuple_GetItem`, `PyList_GetItem`, `PyDict_GetItem`, `PyModule_GetDict`, `PyErr_Occurred`

**Stolen references** (API takes ownership from caller):
`PyTuple_SetItem`, `PyList_SetItem`

### NumPy Zero-Copy Integration

`NumPyBufferView` implements the [Python Buffer Protocol](https://docs.python.org/3.12/c-api/buffer.html) to expose a NumPy `ndarray`'s contiguous memory directly as a Java `ByteBuffer` — without copying. Changes written to the `ByteBuffer` are reflected in the Python object. The view is deallocated via `PyBuffer_Release()` on `close()`; the original `PyObject` is managed separately.

The `fillFromNumpy()` helper makes a defensive copy for cases where lifecycle management is not yet in place (e.g., no Object Pool), avoiding incorrect deallocation.

Endianness alignment between Java and NumPy is validated once at static initializer time.

### Gymnasium API

The `Gym` class mirrors the `import gymnasium as gym` convention. Environments are constructed via `EnvBuilder`, which generates the Python environment script as a `String` executed inside the embedded interpreter. Key features:

- **Wrappers** — `MaxAndSkipObservation`, `GrayscaleObservation`, `ResizeObservation`, `FrameStackObservation`, and others can be chained via `add()`
- **`PyMap`** — type-safe builder for Python dict parameters
- **`varEnvCode`** — UUID-scoped global variable names prevent collisions in the Python interpreter's `globals` dict
- **`IEnv`** — interface providing `reset()`, `step()`, `render()`, `actionSpaceSample()`, and `close()`, backed by the `Env` implementation

### Single-environment and vectorized training flows

> **Why the two flows coexist.** The articles published about this project describe the
> single-environment flow, from the environment to the replay buffer, one transition at a
> time. That flow is kept **exactly as it was** — same class, same methods, same
> behavior — so that anyone following the articles can read the code and recognize it
> immediately. The vectorized flow was added **alongside** it, not on top of it, and the
> duplication is deliberate: a shared abstraction would force the reader to hold two
> mental models (a batch of environments and a single one) while reading a tutorial.
> The cost is a duplicated loop in `AbstractAgent`; the benefit is that neither flow
> compromises the other.

**How to choose the flow** — it is decided by the configuration, not by a flag in the
agent:

| Configuration | Flow |
|---|---|
| `RLConfig.vectorized(NONE)` (default) | `AbstractAgent.train()` — one environment, one transition per step, one gradient step per step |
| `RLConfig.vectorized(SYNC/ASYNC)` + `numberOfEnvs(n)` | `AbstractAgent.trainVectorized()` — `n` environments stepped in lockstep, one batched forward, one gradient step per vectorized step |

Both flows share the same networks, the same losses and the same agents. The agents
themselves are not duplicated: `selectAction()` (single) and `selectActions()` (vectorized)
live side by side in `AbstractAgent`, and the vectorized one only adds the batched
forward pass.

**The replay buffer** — `NEnvReplayBuffer` holds one buffer per environment
(`ReplayBufferFactory` decides which kind: `PrioritizedReplayBuffer`,
`NStepPrioritizedReplayBuffer`, …). The vectorized loop stores each transition with its
environment number (`Experience.envNumber()`), and the buffer routes it to the right
environment. The batch is assembled by sampling every environment and concatenating the
results in environment order. **The batch size must be divisible by the number of
environments.**

![NEnvReplayBuffer: one buffer per environment](docs/explanations/general/nenv_replay_buffer.jpg)

**Auto-reset** — the vectorized environments use the gymnasium default
(`autoreset_mode = NEXT_STEP`): the observation returned by a step that terminates an
environment is its **final** observation, and the **next** step returns the observation of
the freshly reset environment. Therefore the vectorized loop has no special case at all:
it stores the transition with the observation that the step returned, and the next step
starts from that same observation. The `terminated`/`truncated` flags always belong to the
transition that ends at the step they were returned with.

![episodesStart: skipping the autoreset step](docs/explanations/general/episodes_start_flags.jpg)

The vectorized flow in action — 64 environments of Atari Galaxian rendered side by side
by the agent that is training them:

![64 environments of Atari Galaxian training in parallel](docs/explanations/general/parallel-run-galaxian-java-rl.jpg)

## Testing

The suite does not only test the units: `MemoryLeakTest` **trains an agent** and samples
the DJL managers during the training, looking for the resources that grow.

![MemoryLeakTest: trend and spread measure different things](docs/explanations/general/memory_leak_test.jpg)

- **trend** — the median of the last third of the samples minus the median of the first
  third: it catches the leak that keeps growing during the whole training.
- **spread** — the interquartile range of the samples: it catches the leak that grows
  inside each episode and is released with it (the "saw tooth" pattern).

Both must stay under **16** (`MAX_GROWTH`). The test also checks the bound of the replay
buffer, the structure of the networks and the number of managers.

```bash
mvn test
```

or, inside the image that carries the Python environment:

```bash
docker compose -f docker/docker-compose.yml run --rm test
```

The Stable Retro integration tests are the only ones that need the Linux container (see
[the section above](#the-stable-retro-integration-test)).

### The light tests and the heavy tests

The memory leak tests train an agent for thousands of frames and compare the whole series of
snapshots: they are by far the slowest tests of the suite, so they carry the JUnit tag
`slow`. The CI runs the light tests only, and the tag is what tells it which ones to leave
out:

```bash
mvn test -Dtest.excludedGroups=integration,slow   # the light tests (what the CI runs)
mvn test -Dtest.excludedGroups=integration        # everything but the integration tests
```

The `integration` tag is the default of the `test.excludedGroups` property of the `pom.xml`,
so a plain `mvn test` already skips the Stable Retro integration tests.

## Optimization

TODO:

- Use `allocateDirect` with `ByteBuffer` to optimize performance, and manage lifecycle together with DJL to reduce memory copies, using an `ObjectPool` of `DirectByteBuffer`.
- Use ASM and ByteBuddy to manage reference counting of Python objects in Java.
- Explore `Py_NewInterpreterFromConfig()` (Python 3.12+) for per-interpreter GIL to improve multiprocessing utilization.
- Evaluate Gymnasium's [vectorization API](https://gymnasium.farama.org/api/vector/) for parallel environment execution.

## Adding a new component

Use this checklist when adding a new network, buffer, or agent.

- [ ] **Managers are named.** Every `newSubManager()` becomes
  `subMgr(parent, "descriptive-name")`.
- [ ] **Models are named.** Every `Model.newInstance(name, device)`
  becomes `newModel(getClass(), device)`.
- [ ] **AutoCloseable.** The component implements `AutoCloseable` and
  its `close()` closes every sub-manager it owns.
- [ ] **Scoping is explicit.** Any `NDArray` used only inside a block
  is created in a `@Cleanup var sub = subMgr(...)` scope.
- [ ] **Parameters are `tempAttach`-ed.** Long-lived parameters used in
  a scoped computation are `tempAttach`-ed to the scope's sub.
- [ ] **No permanent `attach` to the model manager.** Forward outputs
  and intermediates live in scoped subs, not in the model manager.
- [ ] **`@Cleanup` on forward outputs.** `INetwork.forward` callers
  declare `out` with `@Cleanup`.

## CARLA Integration

Resources for Part 3 of the series:

1. [CARLA Simulator - Python API (Basic)](https://blog.wuhanstudio.uk/blog/carla-tutorial-basic/)
2. [CARLA Simulator - Python API (Intermediate)](https://blog.wuhanstudio.uk/blog/carla-tutorial-intermediate/)
3. [CARLA Simulator - Python API (Advanced)](https://blog.wuhanstudio.uk/blog/carla-tutorial-advanced/)
4. [The CARLA Coordinate System](https://blog.wuhanstudio.uk/blog/carla-coordinate/)

### The observation pipeline

The camera, the lidar raster and the sensors are packed **once** into a flat vector per
sample (53252 values), and each block is sliced back inside the network — the replay
buffer, the PER, the n-step, the C51, the dueling and the noisy nets keep handling a
single `NDArray` per observation.

![CARLA observation: pack once, slice inside the network](docs/explanations/carla/carla_pack_flow.jpg)

### The lidar rasterizer

The point cloud is unpacked into direct buffers (without a copy), the magnitude is
computed by one native SIMD call, the closest point of each cell is kept, and the depth
raster becomes a `(1, cells, cells)` array:

![The lidar rasterizer: from the point cloud to the depth raster](docs/explanations/carla/lidar_rasterizer.jpg)

### The coordinate system

CARLA is **left-handed**: the yaw is a rotation around `z`, and the top view has the `y`
axis pointing down, so the heading vector is `(cos(yaw), sin(yaw))`:

![CARLA is left-handed: the yaw and the top view](docs/explanations/carla/yaw_carla.jpg)

### The CARLA bindings on Maven Central

The JavaCPP bindings of CARLA live in their own repository,
[`guilherme-alves-silve/carla-simulator-javacpp`](https://github.com/guilherme-alves-silve/carla-simulator-javacpp),
and are published to the Maven Central, so this project consumes them like any other
artifact:

```xml
<dependency>
    <groupId>io.github.guilherme-alves-silve</groupId>
    <artifactId>carla-simulator-javacpp</artifactId>
    <version>0.3.0</version>
    <classifier>${os.detected.classifier}</classifier>
</dependency>
```

The release cycle on the Central Portal: the deployment is **validated** by the
validators...

![The deployment validated](docs/explanations/mvn_repository/step-1.jpg)

...then it starts to be **published**...

![The deployment publishing](docs/explanations/mvn_repository/step-2.jpg)

...and ends up **published**, with the coordinates of the artifact:

![The deployment published](docs/explanations/mvn_repository/step-3.jpg)

Before the release, the repository carried two versions...

![The artifact before the release](docs/explanations/mvn_repository/step-4.jpg)

...and now it carries three:

![The artifact with the new version](docs/explanations/mvn_repository/step-5.jpg)

## Extras

Project generated with Maven archetype:

```bash
mvn archetype:generate -DarchetypeGroupId=org.apache.maven.archetypes \
    -DarchetypeArtifactId=maven-archetype-quickstart \
    -DarchetypeVersion=1.5 \
    -DgroupId=br.com.guialves.rflr.dqn \
    -DartifactId=java-rl-dqn-to-rainbow \
    -DinteractiveMode=false
```

### Python Environment Setup

A `gymnasium/` folder at the project root contains:

```
README.md         # uv install instructions + required env vars
requirements.txt  # pinned Python dependencies
```

Key environment variable required by Java (it points the embedded CPython to the
`site-packages` of the virtualenv that carries `gymnasium`, `numpy`, `pygame`, …):

```bash
# Linux / macOS
export JAVA_RL_SITE_PACKAGES=/path/to/java-rl-dqn-to-rainbow/gymnasium/venv/lib/python3.12/site-packages
```

```powershell
# Windows
$env:JAVA_RL_SITE_PACKAGES = "C:\path\to\java-rl-dqn-to-rainbow\gymnasium\venv\Lib\site-packages"
```

Outside Docker the Stable Retro integration tests only work on **Linux/macOS**: the
`stable_retro` wheels are manylinux/macOS only (there is no Windows wheel), and the
embedded CPython is 3.12, so the virtualenv must carry a `stable_retro` built for
Python 3.12. The `stable-retro/.venv` folder of this repository is **not** it: it is a
Python 3.14 shell with only `pip` in it.

```bash
python3.12 -m venv /path/to/venv
/path/to/venv/bin/pip install stable-retro gymnasium
export JAVA_RL_SITE_PACKAGES=/path/to/venv/lib/python3.12/site-packages
mvn test -Prun-integration -Dtest=StableRetroEnvIT
```

On Windows the test is **skipped** (the import of `stable_retro` fails in the embedded
CPython): run it through the container instead, which is the recommended path:

```bash
mvn test -Dtest=StableRetroContainerTest
```

`requirements.txt`:

```
numpy==2.3.5
pygame==2.6.1
matplotlib==3.10.8
gymnasium[classic-control,box2d]==1.2.2
```

---

## AI Usage

### Process

1. **The human writes the code by hand** — The core idea of the project, in this project, the reinforcement learning algorithms and architecture, usually.
2. **Human defines the contract** — The author writes a reference implementation and defines the public interface (methods, signatures, and behavior). 
3. **AI generates alternatives** — AI tools (closed-source and open-source) produce alternative implementations (e.g., converting pointer-based structures to flat arrays) that **must respect the existing interface and signatures**.
4. **Human validates** — The author reviews, tests, and decides whether to accept, modify, or reject each AI-generated variant.
5. **AI generates scripts** - Scripts not used in the main flow, such as `per_evolution_distribution_time.py`, are almost entirely generated by AI, but are also reviewed by the author.
6. **AI generates documentation** - Documentation is almost entirely generated by AI, but is also reviewed by the author.

### Example

- **Human writes**: `SumSegmentTree` (pointer-based) with methods `update()` and `sampleIndexByValueInRange()`
- **AI generates**: `SumSegmentTreeFlat` (flat array-based) with the same interface
- **Human ensures**: Correctness, performance, and style consistency

### Accountability

The author is **fully responsible** for all code — including AI-generated variants. AI is a tool for generating implementation alternatives under human guidance, not an autonomous author.

---

## JVM GC Configuration Reference

### 1. Memory Sizing & Containers

- `-Xms4g -Xmx4g` — Fixed heap; prevents resizing jitter but disables uncommitting RAM.
- `-XX:MaxDirectMemorySize=2g` — Caps off-heap (NIO) memory. **Crucial for JNI/CPython.**
- `-XX:+UseContainerSupport` — Enables awareness of Docker/K8s memory limits.
- `-XX:MaxRAMPercentage=75.0` — Sets heap as % of total container RAM.

### 2. Collector Strategies (Pick ONE)

- **G1 GC (Balanced):** `-XX:+UseG1GC -XX:MaxGCPauseMillis=50`
  Best for general purpose. Use `-XX:+ExplicitGCInvokesConcurrent` to prevent STW on `System.gc()`.
- **ZGC (Low Latency):** `-XX:+UseZGC -XX:ZUncommitDelay=30`
  Sub-10ms pauses. Requires `-Xms < -Xmx` to return memory to OS.
- **Shenandoah (Concurrent):** `-XX:+UseShenandoahGC`
  Ultra-low latency; evacuates heap concurrently with application threads.
- **Serial (Small Apps):** `-XX:+UseSerialGC`
  Use only for micro-containers (<512MB) or CLI tools.

### 3. Dynamic Scaling (G1/Serial)

- `-XX:MinHeapFreeRatio=5` — Min free space before heap expansion.
- `-XX:MaxHeapFreeRatio=20` — Max free space before returning RAM to OS.

### ⚠️ Hybrid System Tip (Java + CPython)

Avoid `MaxRAMPercentage=75`. Use **50.0** instead to ensure the Python runtime and native C libraries have sufficient headroom to avoid OS-level OOM kills.
