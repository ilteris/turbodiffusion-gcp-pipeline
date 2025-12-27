# TurboDiffusion GCP Pipeline: Implementation Plan

This document outlines the tasks required to transition the TurboDiffusion video generation pipeline from prototype to a production-ready "Deep Agent" platform on Google Cloud.

## Phase 1: Environment & Infrastructure Setup
- [x] **GCP Project Configuration**:
    - [x] Update `deploy.py` with `PROJECT_ID`, `REGION`, and `BUCKET`.
    - [x] Ensure Vertex AI, BigQuery, and Artifact Registry APIs are enabled.
- [ ] **BigQuery (The Memory - Metrics)**:
    - [ ] Create dataset `turbodiffusion_metrics`.
    - [ ] Create table `generation_logs` with schema: `timestamp:TIMESTAMP, session_id:STRING, prompt:STRING, vmaf_score:FLOAT, latency_ms:INTEGER, output_uri:STRING`.
- [ ] **Cloud SQL (The Memory - State)**:
    - [ ] Provision a PostgreSQL instance for ADK `PostgresSessionService`.
    - [ ] Configure `adk_agent.py` to use the instance connection string (via Secret Manager for production).
- [ ] **Artifact Registry (The Library)**:
    - [ ] Create a Docker repository for the optimized W8A8 images.

## Phase 2: Training & Distillation
- [x] **Optimize `training/train.py`**:
    - [x] Validate `Distiller` logic against the official TurboDiffusion implementation.
    - [x] Ensure checkpointing is robust and saves to the correct GCS path.
- [ ] **Vertex AI Training Job**:
    - [ ] Test a small-scale distillation (100 steps) on an A100 GPU to verify the pipeline.
    - [ ] Implement hyperparameter tuning for `learning_rate` and `distill_steps`.

## Phase 3: Prediction & Accelerated Inference
- [x] **Refine `prediction/main.py`**:
    - [x] Replace placeholder `gcs://...` with logic using the `google-cloud-storage` library to upload video tensors.
    - [x] Implement a signed URL generator for the frontend/agent response.
- [x] **Finalize `docker/Dockerfile`**:
    - [x] Uncomment and fix `sageattention` installation.
    - [x] Verify `triton` kernels are correctly compiled for the L4 GPU architecture.
- [ ] **Vertex AI Endpoint**:
    - [ ] Deploy the distilled model to a G2 (L4) instance.
    - [ ] Benchmarking: Verify < 5s generation time for 720p output.

## Phase 4: Agent Orchestration (ADK)
- [x] **Enhance `adk_agent.py`**:
    - [x] Implement `log_to_bigquery` using the `google-cloud-bigquery` library.
    - [x] Add error handling and retry logic for the `TurboModel.generate` call.
    - [ ] Integrate session management to remember user style preferences (e.g., "cinematic", "anime").
- [ ] **Agent Tools**:
    - [ ] Define ADK `@tool` functions for status checks and resource monitoring.

## Phase 5: Deployment & Integration
- [ ] **E2E Testing**:
    - [ ] Run `python deploy.py` and monitor the Vertex AI Dashboard.
    - [ ] Use the `adk_agent.py` to trigger a generation request and verify BigQuery logs.
- [ ] **CI/CD**:
    - [ ] (Optional) Set up a Cloud Build trigger to rebuild the image on pushes to the `docker/` directory.
