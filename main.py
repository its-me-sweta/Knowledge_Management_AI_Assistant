"""FastAPI REST Layer + AgentCore Handler — Knowledge Management Assistant"""
import time, uuid, json, logging
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from agents.orchestrator_agent import orchestrate_km

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Knowledge Management Assistant", version="1.0.0")

class KMRequest(BaseModel):
    request_type: str          # INGEST|SEARCH|UPDATE|REVIEW|GENERATE|AUDIT
    content: str               # Document text, URL, or search query
    source: str = "api"        # confluence|notion|sharepoint|upload|url|api
    submitted_by: str = ""
    user_role: str = "engineer"
    user_department: str = "engineering"
    delivery_channel: str = "api"
    document_uri: Optional[str] = ""
    title: Optional[str] = ""

@app.post("/km/request")
async def km_request(req: KMRequest):
    request_id = f"KMR-{uuid.uuid4().hex[:8].upper()}"
    payload = req.dict()
    payload["request_id"] = request_id
    payload["created_at"] = datetime.utcnow().isoformat()
    start = time.time()
    result = orchestrate_km(payload)
    return {"request_id": request_id, "status": "processing",
            "processing_time_ms": round((time.time()-start)*1000), "result": result}

@app.get("/km/request/{request_id}")
async def get_km_request(request_id: str):
    from tools.orchestrator_ingestion_classification_tools import get_knowledge_status
    return get_knowledge_status(request_id)

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "knowledge-management-assistant"}

def handler(event: dict, context) -> dict:
    try:
        result = orchestrate_km(event.get("km_request", event))
        return {"statusCode": 200, "body": json.dumps(result)}
    except Exception as e:
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
