import os
import torch
import uuid
import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from google.cloud import storage
from turbodiffusion import TurboModel

load_dotenv()
app = FastAPI()
model = None
storage_client = storage.Client()
BUCKET_NAME = os.environ.get("OUTPUT_BUCKET", "turbodiffusion-outputs")

@app.on_event("startup")
def load_model():
    global model
    model_path = os.environ.get("AIP_STORAGE_URI", "/prediction/model")
    print(f"Loading TurboDiffusion model from {model_path}")
    
    # Initialize model with optimized kernels
    model = TurboModel(use_sage_attention=True, quantization="W8A8")
    
    # Check if we are in Vertex AI environment or local
    weights_path = os.path.join(model_path, "turbo_model_final.pt")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
    else:
        print(f"Warning: Weights not found at {weights_path}. Running with random weights.")
    
    model.cuda().eval()

@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    prompt = body.get("prompt")
    num_frames = body.get("num_frames", 81)
    
    # TurboDiffusion inference
    with torch.no_grad():
        video_tensor = model.generate(
            prompt=prompt,
            num_frames=num_frames,
            steps=2
        )
    
    # Save video and upload to GCS
    filename = f"{uuid.uuid4()}.mp4"
    temp_path = f"/tmp/{filename}"
    # Assuming video_tensor has a save method or similar logic
    model.save_video(video_tensor, temp_path)
    
    bucket = storage_client.bucket(BUCKET_NAME)
    blob = bucket.blob(f"outputs/{filename}")
    blob.upload_from_filename(temp_path)
    
    # Generate a signed URL (valid for 1 hour)
    url = blob.generate_signed_url(
        version="v4",
        expiration=datetime.timedelta(hours=1),
        method="GET"
    )
    
    os.remove(temp_path)
    
    return {"status": "success", "video_url": url, "gcs_path": f"gs://{BUCKET_NAME}/outputs/{filename}"}

@app.get("/health")
def health():
    return {"status": "healthy"}
