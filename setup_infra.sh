#!/bin/bash

# TurboDiffusion GCP Pipeline Setup & Deployment Script
# This script provisions the "Deep Agent" infrastructure and deploys the model.

set -e

# Load environment variables from .env file
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# --- Configuration ---
# Use variables from .env or fallback to gcloud defaults
PROJECT_ID=${PROJECT_ID:-$(gcloud config get-value project)}
REGION=${REGION:-"us-central1"}
BUCKET_NAME=${BUCKET:-"${PROJECT_ID}-turbodiffusion"}
BUCKET_NAME=${BUCKET_NAME#gs://} # Remove gs:// prefix if present
DB_PASSWORD=${DB_PASSWORD:-"ChangeMe123!"}

IMAGE_NAME="turbodiffusion"
TAG="v1"
REPOSITORY="turbodiffusion"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/${IMAGE_NAME}:${TAG}"

echo "🚀 Starting TurboDiffusion Rig Setup for Project: ${PROJECT_ID}"

# 1. Enable Required APIs
echo "🌐 Enabling GCP APIs..."
gcloud services enable \
    aiplatform.googleapis.com \
    artifactregistry.googleapis.com \
    bigquery.googleapis.com \
    sqladmin.googleapis.com \
    storage.googleapis.com

# 2. Create Storage Bucket
if gsutil ls -b "gs://${BUCKET_NAME}" >/dev/null 2>&1; then
    echo "✅ Bucket gs://${BUCKET_NAME} already exists."
else
    echo "📦 Creating Storage Bucket..."
    gsutil mb -l ${REGION} "gs://${BUCKET_NAME}"
fi

# 3. Provision BigQuery (The Memory - Metrics)
echo "📊 Setting up BigQuery Metrics..."
if bq show --dataset "${PROJECT_ID}:turbodiffusion_metrics" >/dev/null 2>&1; then
    echo "✅ BigQuery dataset already exists."
else
    bq mk --dataset --location=${REGION} turbodiffusion_metrics
    bq mk --table \
      --schema "timestamp:TIMESTAMP,session_id:STRING,prompt:STRING,latency_ms:INTEGER,vmaf_score:FLOAT" \
      "${PROJECT_ID}:turbodiffusion_metrics.generation_logs"
fi

# 4. Provision Cloud SQL (The Memory - State)
echo "💾 Provisioning Cloud SQL (PostgreSQL) for ADK State..."
if gcloud sql instances describe turbodiffusion-memory >/dev/null 2>&1; then
    echo "✅ Cloud SQL instance already exists."
else
    gcloud sql instances create turbodiffusion-memory \
        --database-version=POSTGRES_15 \
        --tier=db-custom-1-3840 \
        --region=${REGION} \
        --root-password="${DB_PASSWORD}"
fi

# 5. Initialize Artifact Registry
echo "🏗️ Creating Artifact Registry..."
if gcloud artifacts repositories describe ${REPOSITORY} --location=${REGION} >/dev/null 2>&1; then
    echo "✅ Artifact Registry already exists."
else
    gcloud artifacts repositories create ${REPOSITORY} \
        --repository-format=docker \
        --location=${REGION}
fi

# 6. Build and Push Docker Image
echo "🐳 Building and Pushing TurboDiffusion Environment..."
gcloud builds submit --tag ${IMAGE_URI} ./docker

echo "--------------------------------------------------------"
echo "✅ Infrastructure Provisioned Successfully!"
echo "--------------------------------------------------------"
echo "Next Steps:"
echo "1. Upload your base Wan2.1 model to: gs://${BUCKET_NAME}/models/"
echo "2. Run 'python deploy.py' to start distillation and deployment."
echo "--------------------------------------------------------"
