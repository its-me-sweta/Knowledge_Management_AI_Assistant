"""
Ingestion Agent — Knowledge Management Assistant
Processes documents from multiple sources: S3 uploads, Confluence, Notion,
SharePoint, web URLs, and direct API submissions.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.ingestion_tools import (
    extract_document_content,
    parse_structured_sources,
    detect_duplicates,
    chunk_document,
    extract_metadata,
    validate_source,
    store_raw_document,
)

logger = logging.getLogger(__name__)

INGESTION_PROMPT = """You are the Ingestion Agent for a Knowledge Management pipeline.

Your responsibilities:
1. Extract content from multiple document sources:
   - PDF documents: Amazon Textract for text and table extraction
   - Word/DOCX: python-docx via Lambda
   - Confluence pages: Confluence REST API
   - Notion pages: Notion API
   - SharePoint: Microsoft Graph API via Lambda
   - Web URLs: web scraping via Lambda (Puppeteer)
   - Plain text / Markdown: direct parsing
   - Video/audio transcripts: Amazon Transcribe

2. Parse structured sources:
   - Extract headings, sections, tables, code blocks, images (alt-text)
   - Preserve document hierarchy (H1 → H2 → H3 → content)
   - Extract hyperlinks and cross-references
   - Identify lists, numbered steps, and callouts

3. Detect duplicates and near-duplicates:
   - Compute document fingerprint (MinHash / SimHash)
   - Compare against existing KB articles (similarity > 0.85 = duplicate)
   - If duplicate: link to original and merge if appropriate

4. Chunk document intelligently:
   - Target chunk size: 512 tokens (optimal for Titan Embed v2)
   - Respect semantic boundaries: never split mid-sentence or mid-table
   - Overlapping chunks: 50-token overlap for context continuity
   - Preserve section headers in each chunk for context

5. Extract metadata:
   - Author, creation date, last modified, source URL
   - Document title, summary (first 200 chars)
   - Word count, reading time estimate
   - Language detection

6. Validate source credibility:
   - Internal: auto-trusted (Confluence, Notion, SharePoint)
   - External: flag for SME review
   - Legal/regulatory: flag for Legal team approval

7. Store raw document and chunks to S3 with metadata in DynamoDB
"""


def build_ingestion_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.0, max_tokens=2048),
        system_prompt=INGESTION_PROMPT,
        tools=[extract_document_content, parse_structured_sources, detect_duplicates,
               chunk_document, extract_metadata, validate_source, store_raw_document],
        name="ingestion_agent",
    )


def ingest_document(request: dict) -> dict:
    agent = build_ingestion_agent()
    prompt = f"""
    Ingest this knowledge document:

    {json.dumps(request, indent=2)}

    Steps:
    1. Call extract_document_content based on source_type and document_uri
    2. Call parse_structured_sources to preserve document hierarchy
    3. Call detect_duplicates against the existing KB
    4. If not duplicate: call chunk_document with 512-token chunks and 50-token overlap
    5. Call extract_metadata from the document
    6. Call validate_source for credibility and required approvals
    7. Call store_raw_document with chunks and metadata

    Return: document_id, chunk_count, duplicate_detected, source_trusted,
            requires_approval, reading_time_minutes
    """
    response = agent(prompt)
    logger.info("Ingestion done for %s", request.get("request_id"))
    return {"agent": "ingestion", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Classification & Taxonomy Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.classification_tools import (
    classify_domain,
    classify_document_type,
    identify_audience,
    extract_keywords,
    detect_entities,
    assign_taxonomy,
    generate_summary,
)

CLASSIFICATION_PROMPT = """You are the Classification & Taxonomy Agent for a Knowledge Management pipeline.

Your responsibilities:
1. Classify the DOMAIN of the knowledge article:
   - engineering:  architecture, code, APIs, infrastructure, devops
   - product:      features, roadmap, user stories, design decisions
   - hr:           policies, benefits, onboarding, performance
   - legal:        contracts, compliance, GDPR, IP, regulations
   - finance:      budgeting, expenses, reporting, procurement
   - operations:   processes, SLAs, vendor management, facilities
   - customer:     support guides, FAQs, troubleshooting, how-tos
   - security:     security policies, incident response, access control

2. Classify the DOCUMENT TYPE:
   - policy:           Rules and requirements employees must follow
   - procedure:        Step-by-step instructions for a process
   - faq:              Frequently asked questions and answers
   - runbook:          Operational procedures for on-call engineers
   - tutorial:         Learning content with examples
   - reference:        Technical reference documentation
   - decision_record:  Architecture or product decision with rationale
   - announcement:     Time-sensitive company update
   - template:         Reusable document or process template

3. Identify the TARGET AUDIENCE:
   - all_staff, engineers, managers, executives, customer_support, customers

4. Extract KEYWORDS (top 10 most relevant terms)

5. Detect named ENTITIES:
   - Products, systems, tools, team names, person names, dates
   - Use Amazon Comprehend for entity extraction

6. Assign TAXONOMY tags following the company taxonomy tree

7. Generate a 2-3 sentence AI SUMMARY of the article

Use Amazon Bedrock Nova Pro for complex classification decisions.
Confidence threshold: if confidence < 0.70, flag for human review.
"""


def build_classification_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=2048),
        system_prompt=CLASSIFICATION_PROMPT,
        tools=[classify_domain, classify_document_type, identify_audience,
               extract_keywords, detect_entities, assign_taxonomy, generate_summary],
        name="classification_agent",
    )


def classify_document(document: dict, ingestion_result: dict) -> dict:
    agent = build_classification_agent()
    prompt = f"""
    Classify and tag this knowledge document:

    Document:
    {json.dumps(document, indent=2)}

    Ingestion Context:
    {json.dumps(ingestion_result, indent=2)}

    Steps:
    1. Call classify_domain based on the document content
    2. Call classify_document_type to identify the knowledge artifact type
    3. Call identify_audience for the target readership
    4. Call extract_keywords to find the 10 most relevant terms
    5. Call detect_entities using Amazon Comprehend
    6. Call assign_taxonomy to apply the company taxonomy tree
    7. Call generate_summary to create a 2-3 sentence AI summary

    Return: domain, document_type, audience, keywords, entities,
            taxonomy_tags, summary, classification_confidence
    """
    response = agent(prompt)
    logger.info("Classification done for document")
    return {"agent": "classification", "response": str(response)}
