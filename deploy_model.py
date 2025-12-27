import os
import sys
from dotenv import load_dotenv
from google.cloud import aiplatform

load_dotenv()

def register_and_deploy_model():
    # Load configuration from environment or defaults
    PROJECT_ID = os.environ.get("PROJECT_ID")
    if not PROJECT_ID:
        print("❌ Error: PROJECT_ID environment variable not set.")
        sys.exit(1)
        
    REGION = os.environ.get("REGION", "us-central1")
    BUCKET = os.environ.get("BUCKET", f"gs://{PROJECT_ID}-turbodiffusion")
    IMAGE_URI = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/turbodiffusion/turbodiffusion:v1"
    ARTIFACT_URI = f"{BUCKET}/output/turbo-distilled/"

    print(f"📡 Initializing Vertex AI in {REGION}...")
    aiplatform.init(project=PROJECT_ID, location=REGION)

    # 1. Upload Model to Vertex AI Registry
    print(f"📦 Uploading TurboDiffusion model from {ARTIFACT_URI}...")
    model = aiplatform.Model.upload(
        display_name="turbodiffusion-w8a8-sage",
        artifact_uri=ARTIFACT_URI,
        serving_container_image_uri=IMAGE_URI,
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        serving_container_environment_variables={
            "OUTPUT_BUCKET": BUCKET.replace("gs://", ""),
        }
    )

    # 2. Create Endpoint
    print("🖥️ Creating Vertex AI Endpoint...")
    endpoint = aiplatform.Endpoint.create(display_name="turbodiffusion-endpoint")

    # 3. Deploy Model to Endpoint
    print("🚀 Deploying model to L4 GPU (g2-standard-12)...")
    model.deploy(
        endpoint=endpoint,
        machine_type="g2-standard-12",
        accelerator_type="NVIDIA_L4",
        accelerator_count=1,
        min_replica_count=1,
        max_replica_count=1,
    )

    print(f"✅ Deployment Complete!")
    print(f"📍 Endpoint Resource Name: {endpoint.resource_name}")
    return endpoint

if __name__ == "__main__":
    register_and_deploy_model()
