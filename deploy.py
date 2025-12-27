import os
from dotenv import load_dotenv
from google.cloud import aiplatform

load_dotenv()

"""
TurboDiffusion Deployment Orchestrator
This script handles the full lifecycle:
1. Training (rCM Distillation) on A100s
2. Deployment (W8A8 + SageAttention) on L4s
"""

PROJECT_ID = os.environ.get("PROJECT_ID", "your-project-id")
REGION = os.environ.get("REGION", "us-central1")
BUCKET = os.environ.get("BUCKET", f"gs://{PROJECT_ID}-turbodiffusion")

aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)

def deploy_pipeline():
    # 1. Image URI from Artifact Registry
    image_uri = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/turbodiffusion/v1"
    
    print(f"Starting rCM Distillation for {PROJECT_ID}...")
    
    # 2. Run Training Job (Distillation)
    # Using A100 for high-memory distillation
    job = aiplatform.CustomContainerTrainingJob(
        display_name="turbodiffusion-distillation-rcm",
        container_uri=image_uri,
        command=["python3", "/app/training/train.py"],
        model_serving_container_image_uri=image_uri,
    )
    
    model = job.run(
        args=[
            "--teacher-model-path", f"{BUCKET}/models/wan2.1-14b.pt",
            "--output-dir", f"{BUCKET}/output/turbo-distilled/",
            "--distill-steps", "1000",
            "--lr", "1e-5"
        ],
        replica_count=1,
        machine_type="a2-highgpu-1g", 
        accelerator_type="NVIDIA_TESLA_A100",
        accelerator_count=1,
    )

    print("Distillation complete. Deploying to G2 (L4) for accelerated inference...")

    # 3. Deploy to Endpoint with L4 GPU (Best for W8A8)
    endpoint = model.deploy(
        machine_type="g2-standard-12",
        accelerator_type="NVIDIA_L4",
        accelerator_count=1,
        env={
            "OUTPUT_BUCKET": BUCKET.replace("gs://", ""),
        }
    )
    print(f"TurboDiffusion Endpoint Live: {endpoint.resource_name}")

if __name__ == "__main__":
    deploy_pipeline()
