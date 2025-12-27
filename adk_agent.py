import os
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.sessions import PostgresSessionService
from google.cloud import bigquery
import torch
import datetime
from turbodiffusion import TurboModel

load_dotenv()

# The "Mind" - An ADK Agent for Video Generation
class TurboVideoAgent:
    def __init__(self, db_url=None, project_id=None):
        # Fallback to env variables if not provided
        db_url = db_url or os.environ.get("DB_URL")
        project_id = project_id or os.environ.get("PROJECT_ID")
        
        # The Memory: Persistent session service
        self.session_service = PostgresSessionService(connection_string=db_url)
        self.bq_client = bigquery.Client(project=project_id)
        self.table_id = f"{project_id}.turbodiffusion_metrics.generation_logs"
        
        # Initialize the Turbo Model with W8A8 and SageAttention
        self.model = TurboModel(use_sage_attention=True, quantization="W8A8")
        self.model.cuda().eval()
        
        # The Agent orchestration
        self.agent = LlmAgent(
            name="turbo_video_director",
            model="gemini-2.0-flash",
            system_prompt="You are an AI video director. You use TurboDiffusion to generate 100x faster videos."
        )

    def generate_video(self, session_id, prompt):
        # Retrieve context from Memory
        context = self.session_service.get_session(session_id)
        
        # Perform 1-2 step inference
        start_time = datetime.datetime.now()
        with torch.no_grad():
            video = self.model.generate(prompt=prompt, steps=2)
        end_time = datetime.datetime.now()
        
        latency_ms = int((end_time - start_time).total_seconds() * 1000)
            
        # Log to BigQuery (The Nervous System feedback)
        self.log_to_bigquery(session_id, prompt, latency_ms)
        
        return video

    def log_to_bigquery(self, session_id, prompt, latency_ms):
        rows_to_insert = [
            {
                "timestamp": datetime.datetime.now().isoformat(),
                "session_id": session_id,
                "prompt": prompt,
                "latency_ms": latency_ms,
                "vmaf_score": 0.0, # Placeholder until quality evaluation is integrated
            }
        ]
        errors = self.bq_client.insert_rows_json(self.table_id, rows_to_insert)
        if errors:
            print(f"Encountered errors while inserting rows: {errors}")
