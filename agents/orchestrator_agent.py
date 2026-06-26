"""
Orchestrator Agent — Knowledge Management Assistant
Coordinates the full knowledge lifecycle pipeline:
Ingestion → Classification → Enrichment → RAG Indexing →
Search & Retrieval → Quality Review → Delivery → Analytics
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.orchestrator_tools import (
    parse_km_request,
    get_knowledge_status,
    update_knowledge_status,
    trigger_review_escalation,
    generate_pipeline_summary,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Orchestrator Agent for a multi-agent Knowledge Management pipeline.

Your responsibilities:
1. Receive knowledge requests from multiple channels:
   - INGEST:   New document/article submitted for the knowledge base
   - SEARCH:   Employee natural-language knowledge query
   - UPDATE:   Request to update or retire existing knowledge
   - REVIEW:   Periodic review of stale or flagged knowledge
   - GENERATE: AI-generated knowledge synthesis from multiple sources
   - AUDIT:    Knowledge base health and gap analysis

2. Classify and route each request:
   - INGEST → Ingestion → Classification → Enrichment → RAG Indexing → Quality Review
   - SEARCH → Classification → RAG Search → Retrieval → Delivery
   - UPDATE → Classification → Enrichment → RAG Re-indexing → Quality Review
   - GENERATE → Synthesis → Classification → RAG Indexing → Quality Review
   - AUDIT → Analytics → Gap Analysis → Report Generation

3. Apply knowledge taxonomy:
   - Domain:   engineering | product | hr | legal | finance | operations | customer
   - Type:     policy | procedure | faq | runbook | tutorial | reference | decision_record
   - Audience: all_staff | engineers | managers | executives | customers | external

4. Enforce quality gates:
   - Every new article must pass AI quality review before going live
   - Articles from EXTERNAL or unverified sources require human SME approval
   - Regulatory/legal documents require Legal team sign-off
   - Stale articles (> 6 months old) auto-trigger review workflow

5. Maintain GDPR-compliant audit trail in DynamoDB
"""


def build_orchestrator() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=2048),
        system_prompt=SYSTEM_PROMPT,
        tools=[parse_km_request, get_knowledge_status, update_knowledge_status,
               trigger_review_escalation, generate_pipeline_summary],
        name="orchestrator_agent",
    )


def orchestrate_km(payload: dict) -> dict:
    agent = build_orchestrator()
    prompt = f"""
    Process this knowledge management request through the full pipeline.

    Request:
    {json.dumps(payload, indent=2)}

    Steps:
    1. Call parse_km_request to classify the request type and routing
    2. Call get_knowledge_status for existing related knowledge
    3. Route through the appropriate agent pipeline
    4. If quality issues or legal content: call trigger_review_escalation
    5. Call generate_pipeline_summary with all agent outputs
    """
    response = agent(prompt)
    logger.info("KM pipeline complete for %s", payload.get("request_id"))
    return {"agent": "orchestrator", "response": str(response)}
