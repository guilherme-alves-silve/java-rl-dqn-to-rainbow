# syntax=docker/dockerfile:1
#
# A single image for everything: training, evaluation, unit tests and the stable-retro
# integration tests.
#
#   docker build -f docker/Dockerfile -t java-rl-dqn-to-rainbow:latest .
#   docker compose -f docker/docker-compose.yml run --rm test
#   docker compose -f docker/docker-compose.yml run --rm test-retro
#
# The image carries the ENVIRONMENT (JDK, Python, the Python packages and the Maven
# dependencies). The CODE is not baked in: it is mounted as a volume, so changing a
# line of Java does not require a rebuild.
#
# The toolchain that compiles the stable-retro core (cmake/g++) lives in the build
# stage only: the final image has the compiled wheel, not the compiler.

# ---------------------------------------------------------------------------
# Stage 1: the Python environment (gymnasium, shimmy and the stable-retro core)
# ---------------------------------------------------------------------------
FROM eclipse-temurin:25-jdk-jammy AS python-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 maven libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 ffmpeg \
    && apt-get purge -y software-properties-common gnupg \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

ENV DEBIAN_FRONTEND=noninteractive

COPY stable-retro/requirements.txt /tmp/requirements.txt

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3.12-venv \
    python3.12-dev \
    build-essential \
    cmake \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python 3.12 must match the embedded CPython of the JVM (cpython 3.12.1 / JavaCPP),
# otherwise the compiled extensions of the site-packages are not loadable.
#
# The packages are the 3.12 ones (python3.12-venv, python3.12-dev) and NOT the generic
# python3-venv/python3-dev: the base image has no Python at all, the deadsnakes PPA above
# brings the 3.12, and the stock python3-dev of jammy is the 3.10. The stable-retro core
# is compiled against the headers of the interpreter that creates the virtualenv, so a
# 3.10 toolchain would build a core that the embedded CPython 3.12 cannot load.
RUN python3.12 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip wheel \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && /opt/venv/bin/pip install --no-cache-dir stable-retro

# ---------------------------------------------------------------------------
# Stage 2: the Maven dependencies of the project (so the container runs offline)
#
# Only the pom is copied: the layer is invalidated by a pom change, not by every
# source change, which keeps the image build fast.
#
# `dependency:go-offline` does NOT fetch everything a `mvn test` needs:
#   - the .pom of some plugin dependencies (maven-filtering is the classic example);
#   - the surefire plugin runtime dependencies (they are resolved when the plugin runs);
#   - the JUnit Platform provider (surefire-junit-platform) and the launcher.
# The commands below fill those gaps, so `mvn -o test` works inside the container.
# ---------------------------------------------------------------------------
FROM eclipse-temurin:25-jdk-jammy AS maven-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends maven \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pom.xml .
# The retry handler is raised because of the DJL PyTorch native: it is a 2.4 GB jar, and
# a connection that dies in the middle of the transfer makes the whole build fail.
RUN mvn -B -q -Dmaven.wagon.http.retryHandler.count=5 dependency:go-offline \
    && mvn -B -q test -DskipTests \
    && mvn -B -q org.apache.maven.plugins:maven-surefire-plugin:3.3.0:help \
    && mvn -B -q dependency:get -Dartifact=org.apache.maven.surefire:surefire-junit-platform:3.3.0

# ---------------------------------------------------------------------------
# Stage 3: the CUDA runtime (the DJL PyTorch native needs it)
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS cuda

# ---------------------------------------------------------------------------
# Stage 4: the image
# ---------------------------------------------------------------------------
FROM eclipse-temurin:25-jdk-jammy AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# python3.12 is installed here (and not only in the builder stage) because the
# virtualenv created there is a set of symlinks to /usr/bin/python3.12: without
# the interpreter, `python` and `pip` inside the container are broken.
#
# libffi7 is the library that the CPython embedded in the JVM (JavaCPP) links to: its
# "_ctypes" extension needs libffi.so.7, while the system libraries of jammy only provide
# libffi.so.8. Without it, "import ctypes" fails inside the embedded interpreter and the
# ASYNC vector environments die (the child process that imports gymnasium cannot load
# _ctypes).
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        maven \
        libffi7 \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        ffmpeg \
    && apt-get purge -y software-properties-common gnupg \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# The Python environment (with the compiled stable-retro core and the ROMs)
COPY --from=python-builder /opt/venv /opt/venv
ENV JAVA_RL_SITE_PACKAGES=/opt/venv/lib/python3.12/site-packages
ENV PATH=/opt/venv/bin:${PATH}

# The pre-fetched Maven dependencies: the container runs `mvn -o` without network access.
# Do NOT mount a volume over /root/.m2: it would shadow this repository.
COPY --from=maven-builder /root/.m2 /root/.m2

# The CUDA libraries
COPY --from=cuda /usr/local/cuda-12.4 /usr/local/cuda-12.4
ENV LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:/usr/lib/x86_64-linux-gnu

WORKDIR /build
COPY docker/entrypoint.sh /app/entrypoint.sh
COPY docker/run-integration-tests.sh /app/run-integration-tests.sh
RUN chmod +x /app/entrypoint.sh /app/run-integration-tests.sh

# The outputs are mounted from the host
VOLUME ["/app/output_models", "/app/output_evaluations", "/app/docs"]

ENTRYPOINT ["/app/entrypoint.sh"]
