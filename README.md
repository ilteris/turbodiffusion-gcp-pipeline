# TurboDiffusion on Google Cloud: Deep Agent Platform

This project implements a production-grade video generation pipeline based on the **TurboDiffusion** framework (arXiv:2512.16093). By leveraging the full Google Cloud AI stack, it achieves **100–200× acceleration** of state-of-the-art video models like Wan2.1, reducing generation time from minutes to seconds.

---

## 📖 Deep Dive: The TurboDiffusion Paper (arXiv:2512.16093)

TurboDiffusion is a comprehensive acceleration framework designed to overcome the "Inference Wall" of video diffusion models. It focuses on four critical optimizations that work cumulatively to deliver unprecedented performance without sacrificing visual fidelity.

### 1. SageAttention (The "How")

Standard attention (Softmax) has quadratic complexity $O(N^2)$. TurboDiffusion employs **SageAttention**, the world's first technical solution for INT8/INT4 quantized attention.

- **What:** It compresses weights and activations into low-bit integers.
- **Why:** This allows the attention mechanism to leverage NVIDIA Tensor Cores at full speed, drastically reducing the memory bandwidth bottleneck.

### 2. Sparse-Linear Attention - SLA (The "What")

While SageAttention speeds up the math, **SLA** reduces the amount of math required.

- **How:** It identifies "sparse" regions in the video frames—areas where pixels have high mutual information—and ignores redundant computations. It combines this with linear complexity, ensuring that memory usage doesn't explode as video resolution increases.
- **Why:** It makes 720p and 1080p video generation feasible on single-GPU instances (like the NVIDIA L4).

### 3. rCM Distillation (The "Why")

Standard diffusion models require 50–100 sampling steps. TurboDiffusion uses **Rectified Flow-based Consistency Model (rCM)** distillation.

- **What:** It "distills" the knowledge of a large teacher model (Wan2.1) into a student model that can generate high-quality outputs in just **1 to 2 steps**.
- **Why:** This is the primary driver of the 100x speedup, moving from iterative denoising to near-instantaneous generation.

### 4. W8A8 Quantization

The entire model (both weights and activations) is quantized to 8-bit integers using a **block-wise 128x128 strategy**.

- **What:** Halves the model's memory footprint and doubles the inference throughput.
- **Why:** Optimized specifically for the **NVIDIA L4 (G2 instances)**, providing the best performance-per-dollar for production workloads.

---

## 🏗️ The "Rig" Architecture

We deploy this as a "Deep Agent" platform on Google Cloud:

- **Mind**: Gemini 2.0 Flash (via Google ADK) acting as the "Video Director."
- **Memory**:
  - **BigQuery**: Logs every generation (Latency, Prompt, VMAF) for deep evaluation.
  - **Cloud SQL**: Persistent ADK session storage so the agent "remembers" your style.
- **Filesystem**: Cloud Storage (GCS) for hosting weights and generated artifacts.
- **Execution**: Vertex AI Training (A100s for distillation) and Prediction (L4s for inference).

---

## 🚀 Getting Started

### 1. Prerequisites

- A GCP Project with billing enabled.
- `gcloud` CLI installed and authenticated.
- Python 3.9+ with `google-cloud-aiplatform` and `google-adk` installed.

### 2. Provision Infrastructure

Run the automated setup script to create your BigQuery tables, Cloud SQL instance, and Artifact Registry.

```bash
chmod +x setup_infra.sh
./setup_infra.sh
```

### 3. Prepare the Teacher Model

Upload the base Wan2.1 model weights to your new GCS bucket:
```bash
gsutil cp wan2.1-14b.pt gs://[YOUR_PROJECT_ID]-turbodiffusion/models/
```

### 4. Distill & Deploy

The deployment is a two-stage process:

1. **Distillation**: Run `python deploy.py` to start the Vertex AI Custom Training job. This will produce the distilled `turbo_model_final.pt`.
2. **Serving**: Run the deployment script to register the model and spin up an L4 endpoint.

```bash
export PROJECT_ID=$(gcloud config get-value project)
python deploy_model.py
```

### 5. Generate Video

Use the ADK Agent to trigger a generation:
```python
from adk_agent import TurboVideoAgent

agent = TurboVideoAgent(db_url="[YOUR_SQL_URL]", project_id="[YOUR_PROJECT_ID]")
video_url = agent.generate_video(session_id="user_123", prompt="A futuristic cityscape at sunset")
print(f"Video ready at: {video_url}")
```

---
*Refer to the [arXiv:2512.16093](https://arxiv.org/abs/2512.16093) paper for more technical details.*
