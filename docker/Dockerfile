# Base image with CUDA and PyTorch
FROM us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-3:latest

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Install TurboDiffusion and its dependencies
RUN pip install --no-cache-dir \
    triton \
    xformers \
    bitsandbytes \
    safetensors \
    sentencepiece \
    google-cloud-bigquery \
    google-cloud-storage \
    python-dotenv

# Install SageAttention (optimized kernels for Ada/Hopper)
RUN pip install sageattention==1.0.6

# Clone the TurboDiffusion reference implementation
RUN git clone https://github.com/chenjianfei/TurboDiffusion-official.git /app/turbodiffusion

WORKDIR /app/turbodiffusion
RUN pip install -e .

# Copy local training/prediction scripts
COPY training/ /app/training/
COPY prediction/ /app/prediction/

ENV PYTHONPATH=$PYTHONPATH:/app/turbodiffusion
