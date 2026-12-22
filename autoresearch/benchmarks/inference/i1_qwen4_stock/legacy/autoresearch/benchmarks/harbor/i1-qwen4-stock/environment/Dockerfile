FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
RUN pip install --no-cache-dir transformers==5.27.1 accelerate safetensors nvidia-ml-py
ENV HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app/workspace
COPY engine.py /opt/starter/engine.py
COPY engine.py /app/workspace/engine.py
