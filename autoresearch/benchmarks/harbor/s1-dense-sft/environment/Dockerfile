# Harbor Environment Dockerfile for S1 Dense Full SFT (RTX 5090 / CUDA)
# Build context should be the repository root containing `autoresearch/`.

FROM nvcr.io/nvidia/pytorch:25.02-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH=/opt/autoresearch:/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

# Lightweight runtime deps (weights & frozen datasets are bind-mounted :ro via docker-compose.yaml)
RUN pip install --no-cache-dir \
    safetensors \
    pyyaml \
    transformers

# Install read-only autoresearch package (harness hooks + pipeline + skills)
WORKDIR /opt/autoresearch
COPY autoresearch /opt/autoresearch/autoresearch
RUN chmod -R a-w /opt/autoresearch/autoresearch/harness \
    /opt/autoresearch/autoresearch/benchmarks \
    /opt/autoresearch/autoresearch/skills

# Prepare /app with writable /app/workspace initialized from v0 scaffold & clean git commit
WORKDIR /app
RUN mkdir -p /app/workspace /app/runs /mnt/models /mnt/frozen_train /logs/verifier && \
    cp /opt/autoresearch/autoresearch/templates/s1_dense_sft_v0/*.py /app/workspace/ && \
    cp /opt/autoresearch/autoresearch/benchmarks/training/s1_dense_sft/task.yaml /app/task.yaml && \
    cp /opt/autoresearch/autoresearch/benchmarks/training/s1_dense_sft/PROBLEM.md /app/PROBLEM.md && \
    cp /opt/autoresearch/autoresearch/AGENTS.md /app/AGENTS.md && \
    ln -s /opt/autoresearch/autoresearch/skills /app/skills && \
    chmod a-w /app/task.yaml /app/AGENTS.md && \
    printf "runs/\n__pycache__/\n*.pyc\n" > /app/.gitignore && \
    git init && \
    git config user.email "autoresearch@llama-factory.local" && \
    git config user.name "AutoResearch" && \
    git add workspace .gitignore && \
    git commit -m "autoresearch(v0): initial standalone S1 scaffold"

CMD ["sleep", "infinity"]
