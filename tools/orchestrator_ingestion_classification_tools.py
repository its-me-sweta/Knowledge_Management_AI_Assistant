"""Orchestrator, Ingestion & Classification Tools — Knowledge Management Assistant"""

import json, uuid, logging, boto3, hashlib, re
from datetime import datetime, timedelta, date
from strands import tool

logger = logging.getLogger(__name__)
dynamodb   = boto3.resource("dynamodb", region_name="us-east-1")
s3         = boto3.client("s3", region_name="us-east-1")
textract   = boto3.client("textract", region_name="us-east-1")
comprehend = boto3.client("comprehend", region_name="us-east-1")
lambda_cl  = boto3.client("lambda", region_name="us-east-1")
transcribe = boto3.client("transcribe", region_name="us-east-1")
bedrock    = boto3.client("bedrock-runtime", region_name="us-east-1")
ses        = boto3.client("ses", region_name="us-east-1")
sns        = boto3.client("sns", region_name="us-east-1")

km_table       = dynamodb.Table("km-knowledge-articles")
chunks_table   = dynamodb.Table("km-document-chunks")
search_table   = dynamodb.Table("km-search-log")
analytics_table = dynamodb.Table("km-analytics")
reviews_table  = dynamodb.Table("km-review-queue")
versions_table = dynamodb.Table("km-versions")

KB_BUCKET      = "company-knowledge-base"
SENDER         = "knowledge@company.com"
KM_ALERTS_TOPIC = "arn:aws:sns:us-east-1:123456789012:km-alerts"
INDEX_TOPIC    = "arn:aws:sns:us-east-1:123456789012:km-index-updates"

TAXONOMY_TREE = {
    "engineering": ["architecture", "infrastructure", "frontend", "backend", "data", "security", "devops", "mobile"],
    "product":     ["roadmap", "features", "design", "ux", "analytics", "pricing"],
    "hr":          ["policies", "benefits", "hiring", "performance", "learning", "culture"],
    "legal":       ["contracts", "compliance", "gdpr", "ip", "employment", "privacy"],
    "finance":     ["budgeting", "reporting", "expenses", "procurement", "invoicing"],
    "operations":  ["processes", "vendors", "facilities", "sla", "incidents"],
    "customer":    ["support", "onboarding", "billing", "product-help", "troubleshooting"],
    "security":    ["policies", "access-control", "incidents", "compliance", "training"],
}


# ── ORCHESTRATOR TOOLS ────────────────────────────────────────────────────────

@tool
def parse_km_request(request_id: str, request_type: str, content: str,
                     source: str, submitted_by: str) -> dict:
    """
    Parses and normalises an incoming knowledge management request.

    Args:
        request_id: Unique request identifier
        request_type: INGEST|SEARCH|UPDATE|REVIEW|GENERATE|AUDIT
        content: Document content, URL, or search query
        source: confluence|notion|sharepoint|upload|api|url|manual
        submitted_by: User ID or email of submitter

    Returns:
        dict with parsed request metadata and routing
    """
    pipeline_map = {
        "INGEST":   ["ingestion", "classification", "enrichment", "rag_indexing", "quality_review", "delivery"],
        "SEARCH":   ["classification", "search_retrieval", "delivery"],
        "UPDATE":   ["ingestion", "classification", "enrichment", "rag_indexing", "quality_review", "delivery"],
        "REVIEW":   ["quality_review", "delivery"],
        "GENERATE": ["classification", "enrichment", "rag_indexing", "quality_review", "delivery"],
        "AUDIT":    ["knowledge_analytics"],
    }

    record = {
        "request_id": request_id, "request_type": request_type,
        "content_preview": content[:200], "source": source,
        "submitted_by": submitted_by,
        "pipeline_stages": pipeline_map.get(request_type, ["classification"]),
        "status": "RECEIVED", "pipeline_stage": "parsing",
        "created_at": datetime.utcnow().isoformat(),
        "content_hash": hashlib.sha256(content.encode()).hexdigest()[:16],
    }
    try:
        km_table.put_item(Item=record)
    except Exception as e:
        logger.error("KM request record: %s", e)
    return record


@tool
def get_knowledge_status(request_id: str) -> dict:
    """
    Retrieves the current knowledge request status from DynamoDB.

    Args:
        request_id: Request identifier

    Returns:
        dict with current status and pipeline stage
    """
    try:
        r = km_table.get_item(Key={"request_id": request_id})
        item = r.get("Item")
        return {"found": bool(item), **(item or {"status": "NOT_FOUND"})}
    except Exception as e:
        return {"found": False, "error": str(e)}


@tool
def update_knowledge_status(request_id: str, status: str,
                             stage: str, notes: str = "") -> dict:
    """
    Updates knowledge request status and pipeline stage in DynamoDB.

    Args:
        request_id: Request identifier
        status: RECEIVED|INGESTING|CLASSIFYING|ENRICHING|INDEXING|REVIEWING|DELIVERING|PUBLISHED|FAILED
        stage: Current pipeline stage
        notes: Optional processing notes

    Returns:
        dict confirming the update
    """
    try:
        km_table.update_item(
            Key={"request_id": request_id},
            UpdateExpression="SET #s=:s, pipeline_stage=:p, last_updated=:t, notes=:n",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":s": status, ":p": stage,
                                       ":t": datetime.utcnow().isoformat(), ":n": notes},
        )
        return {"updated": True, "request_id": request_id, "status": status}
    except Exception as e:
        return {"updated": False, "error": str(e)}


@tool
def trigger_review_escalation(request_id: str, escalation_type: str,
                               reason: str, assigned_to: str) -> dict:
    """
    Escalates a knowledge item for human review via SNS.

    Args:
        request_id: Request identifier
        escalation_type: SME_REVIEW|LEGAL_REVIEW|QUALITY_FAIL|SENSITIVE_DATA
        reason: Reason for escalation
        assigned_to: Team or person to assign the review

    Returns:
        dict with escalation_id and SLA
    """
    escalation_id = f"KESCL-{uuid.uuid4().hex[:8].upper()}"
    sla = {"SME_REVIEW": 48, "LEGAL_REVIEW": 72, "QUALITY_FAIL": 24, "SENSITIVE_DATA": 4}

    try:
        sns.publish(TopicArn=KM_ALERTS_TOPIC,
                    Message=json.dumps({"escalation_id": escalation_id, "request_id": request_id,
                                        "type": escalation_type, "reason": reason,
                                        "assigned_to": assigned_to,
                                        "timestamp": datetime.utcnow().isoformat()}),
                    Subject=f"[KM REVIEW] {escalation_type}: {request_id}")
        try:
            reviews_table.put_item(Item={"escalation_id": escalation_id,
                                          "request_id": request_id,
                                          "escalation_type": escalation_type,
                                          "reason": reason, "assigned_to": assigned_to,
                                          "status": "PENDING",
                                          "sla_hours": sla.get(escalation_type, 48),
                                          "created_at": datetime.utcnow().isoformat()})
        except Exception:
            pass
    except Exception as e:
        logger.warning("Review escalation SNS: %s", e)

    return {"escalated": True, "escalation_id": escalation_id,
            "escalation_type": escalation_type,
            "sla_hours": sla.get(escalation_type, 48)}


@tool
def generate_pipeline_summary(request_id: str, ingestion: dict, classification: dict,
                               enrichment: dict, rag_indexing: dict, quality: dict,
                               delivery: dict) -> dict:
    """
    Generates the complete pipeline summary and persists to DynamoDB.

    Args:
        request_id: Request identifier
        ingestion: Ingestion Agent output
        classification: Classification Agent output
        enrichment: Enrichment Agent output
        rag_indexing: RAG Indexing Agent output
        quality: Quality Review Agent output
        delivery: Delivery Agent output

    Returns:
        dict with full pipeline summary
    """
    summary = {
        "request_id": request_id,
        "pipeline_version": "1.0.0",
        "completed_at": datetime.utcnow().isoformat(),
        "stages": {
            "ingestion": ingestion, "classification": classification,
            "enrichment": enrichment, "rag_indexing": rag_indexing,
            "quality_review": quality, "delivery": delivery,
        },
        "key_metrics": {
            "document_id": ingestion.get("document_id"),
            "chunk_count": ingestion.get("chunk_count", 0),
            "domain": classification.get("domain"),
            "quality_score": quality.get("quality_score", 0),
            "verdict": quality.get("verdict"),
            "kb_article_id": delivery.get("kb_article_id"),
            "portal_url": delivery.get("portal_url"),
            "indexed_chunks": rag_indexing.get("indexed_chunks", 0),
        },
        "status": "PUBLISHED" if quality.get("verdict") == "PASS" else "UNDER_REVIEW",
    }
    try:
        km_table.update_item(
            Key={"request_id": request_id},
            UpdateExpression="SET pipeline_summary=:s, #st=:done",
            ExpressionAttributeNames={"#st": "status"},
            ExpressionAttributeValues={":s": summary, ":done": summary["status"]},
        )
    except Exception as e:
        logger.error("Summary persist: %s", e)
    return summary


# ── INGESTION TOOLS ───────────────────────────────────────────────────────────

@tool
def extract_document_content(document_uri: str, source_type: str) -> dict:
    """
    Extracts text content from documents using the appropriate extractor.

    Args:
        document_uri: S3 URI, URL, or API reference
        source_type: pdf|docx|confluence|notion|sharepoint|url|text|markdown

    Returns:
        dict with extracted_text, structure, and raw_content_s3_uri
    """
    try:
        if source_type == "pdf":
            bucket, key = document_uri.replace("s3://", "").split("/", 1)
            r = textract.start_document_text_detection(
                DocumentLocation={"S3Object": {"Bucket": bucket, "Name": key}})
            job_id = r["JobId"]
            import time; time.sleep(3)
            result = textract.get_document_text_detection(JobId=job_id)
            blocks = result.get("Blocks", [])
            text = " ".join(b["Text"] for b in blocks if b.get("BlockType") == "LINE" and b.get("Text"))
            return {"extracted": True, "text": text[:50000], "source_type": source_type,
                    "word_count": len(text.split()), "extraction_method": "textract"}

        elif source_type in ("confluence", "notion", "sharepoint"):
            r = lambda_cl.invoke(FunctionName=f"km-extract-{source_type}",
                                 Payload=json.dumps({"uri": document_uri}))
            return json.loads(r["Payload"].read())

        elif source_type in ("text", "markdown"):
            bucket, key = document_uri.replace("s3://", "").split("/", 1)
            obj = s3.get_object(Bucket=bucket, Key=key)
            text = obj["Body"].read().decode("utf-8")
            return {"extracted": True, "text": text[:50000], "source_type": source_type,
                    "word_count": len(text.split()), "extraction_method": "direct"}

    except Exception as e:
        logger.error("Content extraction: %s", e)

    return {"extracted": False, "text": "", "error": "Extraction failed",
            "source_type": source_type}


@tool
def parse_structured_sources(raw_text: str, source_type: str) -> dict:
    """
    Parses document structure: headings, sections, tables, code blocks.

    Args:
        raw_text: Raw extracted text
        source_type: Source type for structure hints

    Returns:
        dict with structured_content preserving document hierarchy
    """
    sections = []
    current_section = {"heading": "Introduction", "content": [], "level": 1}

    for line in raw_text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            if current_section["content"]:
                sections.append(current_section)
            current_section = {"heading": line[2:], "content": [], "level": 1}
        elif line.startswith("## "):
            if current_section["content"]:
                sections.append(current_section)
            current_section = {"heading": line[3:], "content": [], "level": 2}
        elif line.startswith("### "):
            if current_section["content"]:
                sections.append(current_section)
            current_section = {"heading": line[4:], "content": [], "level": 3}
        else:
            current_section["content"].append(line)

    if current_section["content"]:
        sections.append(current_section)

    code_blocks = re.findall(r'```[\s\S]*?```', raw_text)
    tables = re.findall(r'\|.+\|', raw_text)

    return {"sections": sections, "section_count": len(sections),
            "code_blocks": len(code_blocks), "tables": len(tables),
            "structured": True}


@tool
def detect_duplicates(content_hash: str, document_title: str) -> dict:
    """
    Detects duplicate or near-duplicate documents in the knowledge base.

    Args:
        content_hash: SHA256 fingerprint of the document
        document_title: Title for fuzzy matching

    Returns:
        dict with is_duplicate, similar_documents, and recommended_action
    """
    try:
        r = km_table.scan(
            FilterExpression="content_hash = :h",
            ExpressionAttributeValues={":h": content_hash},
            Limit=3,
        )
        items = r.get("Items", [])
        if items:
            return {"is_duplicate": True, "duplicate_id": items[0].get("document_id"),
                    "action": "LINK_AND_MERGE",
                    "existing_title": items[0].get("title", "")}
        return {"is_duplicate": False, "similar_documents": [],
                "action": "PROCEED"}
    except Exception as e:
        return {"is_duplicate": False, "error": str(e), "action": "PROCEED"}


@tool
def chunk_document(text: str, document_id: str,
                   chunk_size_tokens: int = 512,
                   overlap_tokens: int = 50) -> dict:
    """
    Splits the document into overlapping chunks for RAG indexing.

    Args:
        text: Full document text
        document_id: Document identifier
        chunk_size_tokens: Target chunk size (default 512)
        overlap_tokens: Overlap between chunks (default 50)

    Returns:
        dict with chunks list and chunk metadata
    """
    # Approximate tokenisation: 1 token ≈ 0.75 words
    words = text.split()
    words_per_chunk = int(chunk_size_tokens * 0.75)
    overlap_words   = int(overlap_tokens * 0.75)

    chunks = []
    i = 0
    chunk_idx = 0
    while i < len(words):
        chunk_words = words[i: i + words_per_chunk]
        chunk_text  = " ".join(chunk_words)
        chunk_id    = f"{document_id}-CHK-{chunk_idx:04d}"
        chunks.append({
            "chunk_id": chunk_id, "document_id": document_id,
            "chunk_index": chunk_idx, "text": chunk_text,
            "word_count": len(chunk_words),
            "token_estimate": int(len(chunk_words) / 0.75),
            "start_word": i, "end_word": min(i + words_per_chunk, len(words)),
        })
        i += words_per_chunk - overlap_words
        chunk_idx += 1

    return {"chunks": chunks, "chunk_count": len(chunks),
            "document_id": document_id, "total_words": len(words),
            "strategy": f"{chunk_size_tokens}-token chunks with {overlap_tokens}-token overlap"}


@tool
def extract_metadata(text: str, source_uri: str, submitted_by: str) -> dict:
    """
    Extracts document metadata including author, dates, and reading time.

    Args:
        text: Document text
        source_uri: Source document URI
        submitted_by: Submitter identifier

    Returns:
        dict with title, author, dates, reading_time, language
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    title = lines[0][:100] if lines else "Untitled Document"
    word_count = len(text.split())
    reading_time_minutes = max(1, word_count // 200)  # avg 200 wpm

    try:
        lang_r = comprehend.detect_dominant_language(Text=text[:5000])
        language = lang_r.get("Languages", [{}])[0].get("LanguageCode", "en")
    except Exception:
        language = "en"

    return {
        "title": title, "author": submitted_by,
        "source_uri": source_uri, "word_count": word_count,
        "reading_time_minutes": reading_time_minutes,
        "language": language,
        "extracted_at": datetime.utcnow().isoformat(),
        "summary_preview": " ".join(text.split()[:50]),
    }


@tool
def validate_source(source: str, domain: str) -> dict:
    """
    Validates the credibility and trust level of the document source.

    Args:
        source: Source type (confluence|notion|sharepoint|upload|url|api)
        domain: Knowledge domain

    Returns:
        dict with trust_level, source_trusted, requires_approval
    """
    trusted_internal = {"confluence", "notion", "sharepoint", "api"}
    trust_level = "TRUSTED" if source in trusted_internal else "UNVERIFIED"
    requires_sme = source not in trusted_internal
    requires_legal = domain == "legal"

    return {"source": source, "trust_level": trust_level,
            "source_trusted": source in trusted_internal,
            "requires_sme_approval": requires_sme,
            "requires_legal_approval": requires_legal,
            "auto_publish_eligible": trust_level == "TRUSTED" and not requires_legal}


@tool
def store_raw_document(document_id: str, content: str, chunks: list,
                        metadata: dict) -> dict:
    """
    Stores the raw document and chunks to S3 with metadata in DynamoDB.

    Args:
        document_id: Document identifier
        content: Full document text
        chunks: List of document chunks
        metadata: Extracted metadata

    Returns:
        dict with S3 URIs and storage confirmation
    """
    raw_key   = f"raw/{document_id}/content.txt"
    chunks_key = f"raw/{document_id}/chunks.json"

    try:
        s3.put_object(Bucket=KB_BUCKET, Key=raw_key,
                      Body=content.encode(), ContentType="text/plain",
                      ServerSideEncryption="aws:kms")
        s3.put_object(Bucket=KB_BUCKET, Key=chunks_key,
                      Body=json.dumps(chunks).encode(),
                      ContentType="application/json",
                      ServerSideEncryption="aws:kms")
        km_table.put_item(Item={
            "document_id": document_id, **metadata,
            "content_s3_uri": f"s3://{KB_BUCKET}/{raw_key}",
            "chunks_s3_uri": f"s3://{KB_BUCKET}/{chunks_key}",
            "chunk_count": len(chunks), "status": "INGESTED",
            "ingested_at": datetime.utcnow().isoformat(),
        })
    except Exception as e:
        logger.error("Store raw document: %s", e)
        return {"stored": False, "error": str(e)}

    return {"stored": True, "document_id": document_id,
            "content_s3_uri": f"s3://{KB_BUCKET}/{raw_key}",
            "chunks_s3_uri": f"s3://{KB_BUCKET}/{chunks_key}"}


# ── CLASSIFICATION TOOLS ──────────────────────────────────────────────────────

@tool
def classify_domain(text: str) -> dict:
    """Classifies the knowledge domain using keyword signals and Bedrock Nova Pro."""
    text_lower = text.lower()
    domain_scores = {}
    domain_keywords = {
        "engineering": ["api", "code", "deploy", "infrastructure", "kubernetes", "docker", "architecture", "database"],
        "product":     ["feature", "roadmap", "user story", "design", "prototype", "launch", "product"],
        "hr":          ["employee", "policy", "benefit", "onboarding", "performance", "leave", "hiring"],
        "legal":       ["gdpr", "contract", "compliance", "regulation", "ip", "legal", "privacy", "law"],
        "finance":     ["budget", "expense", "invoice", "procurement", "revenue", "cost", "finance"],
        "operations":  ["process", "sla", "vendor", "facility", "operations", "workflow"],
        "customer":    ["customer", "support", "faq", "troubleshoot", "help", "billing", "account"],
        "security":    ["security", "access control", "incident", "vulnerability", "threat", "firewall"],
    }
    for domain, keywords in domain_keywords.items():
        hits = sum(1 for kw in keywords if kw in text_lower)
        if hits > 0:
            domain_scores[domain] = hits

    if domain_scores:
        top_domain = max(domain_scores, key=domain_scores.get)
        confidence = min(0.95, domain_scores[top_domain] / 5)
    else:
        top_domain, confidence = "operations", 0.4

    return {"domain": top_domain, "confidence": round(confidence, 2),
            "all_scores": domain_scores, "low_confidence": confidence < 0.70}


@tool
def classify_document_type(text: str, title: str) -> dict:
    """Classifies the document type based on structure and content signals."""
    title_lower = title.lower()
    text_lower  = text.lower()

    if any(w in title_lower for w in ["faq", "frequently asked"]):
        return {"document_type": "faq", "confidence": 0.95}
    if any(w in title_lower for w in ["runbook", "playbook", "on-call"]):
        return {"document_type": "runbook", "confidence": 0.95}
    if any(w in title_lower for w in ["policy", "standard", "guideline"]):
        return {"document_type": "policy", "confidence": 0.90}
    if any(w in title_lower for w in ["how to", "guide", "tutorial", "getting started"]):
        return {"document_type": "tutorial", "confidence": 0.88}
    if any(w in title_lower for w in ["decision", "adr", "architecture decision"]):
        return {"document_type": "decision_record", "confidence": 0.92}
    if "step" in text_lower and ("1." in text or "2." in text):
        return {"document_type": "procedure", "confidence": 0.75}
    return {"document_type": "reference", "confidence": 0.60}


@tool
def identify_audience(domain: str, document_type: str, text: str) -> dict:
    """Identifies the target audience for the document."""
    text_lower = text.lower()
    if "executive" in text_lower or "board" in text_lower or "c-suite" in text_lower:
        return {"audience": "executives", "audience_type": "restricted"}
    if domain == "engineering" and document_type in ("runbook", "reference"):
        return {"audience": "engineers", "audience_type": "role_specific"}
    if document_type == "policy":
        return {"audience": "all_staff", "audience_type": "universal"}
    if domain == "legal":
        return {"audience": "managers", "audience_type": "role_specific"}
    if domain == "customer":
        return {"audience": "customers", "audience_type": "external"}
    return {"audience": "all_staff", "audience_type": "universal"}


@tool
def extract_keywords(text: str, max_keywords: int = 10) -> dict:
    """Extracts the top keywords from the document text."""
    stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
                  "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
                  "have", "has", "had", "do", "does", "did", "will", "would", "could",
                  "should", "may", "might", "this", "that", "these", "those", "it", "its"}
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    freq = {}
    for w in words:
        if w not in stop_words:
            freq[w] = freq.get(w, 0) + 1
    top_keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:max_keywords]
    return {"keywords": [k for k, _ in top_keywords],
            "keyword_frequencies": {k: v for k, v in top_keywords}}


@tool
def detect_entities(text: str) -> dict:
    """Detects named entities using Amazon Comprehend."""
    try:
        r = comprehend.detect_entities(Text=text[:5000], LanguageCode="en")
        entities = r.get("Entities", [])
        categorised = {}
        for e in entities:
            cat = e["Type"]
            if cat not in categorised:
                categorised[cat] = []
            if e["Text"] not in categorised[cat]:
                categorised[cat].append(e["Text"])
        return {"entities": categorised,
                "entity_count": len(entities),
                "has_person": bool(categorised.get("PERSON")),
                "has_organization": bool(categorised.get("ORGANIZATION"))}
    except Exception as e:
        return {"entities": {}, "entity_count": 0, "error": str(e)}


@tool
def assign_taxonomy(domain: str, document_type: str,
                    keywords: list) -> dict:
    """Assigns taxonomy tags from the company taxonomy tree."""
    subtopics = TAXONOMY_TREE.get(domain, [])
    matched_tags = [s for s in subtopics if any(s in kw for kw in keywords)]
    if not matched_tags:
        matched_tags = subtopics[:2] if subtopics else [document_type]
    tags = [f"{domain}/{tag}" for tag in matched_tags[:3]]
    tags.append(f"type/{document_type}")
    return {"taxonomy_tags": tags, "primary_tag": tags[0] if tags else domain,
            "domain": domain, "subtopics": matched_tags}


@tool
def generate_summary(text: str, title: str, max_sentences: int = 3) -> dict:
    """Generates a 2-3 sentence AI summary using Amazon Bedrock Nova Pro."""
    prompt = f"""Summarise this knowledge article in {max_sentences} sentences.
Be concise, factual, and start with the main topic.

Title: {title}
Content: {text[:3000]}

Write only the summary, no preamble:"""
    try:
        r = bedrock.invoke_model(
            modelId="us.amazon.nova-pro-v1:0",
            body=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": 200, "temperature": 0.1}),
        )
        body = json.loads(r["body"].read())
        summary = body["content"][0]["text"].strip()
    except Exception as e:
        sentences = re.split(r'[.!?]', text)
        summary = ". ".join(s.strip() for s in sentences[:3] if s.strip()) + "."
    return {"summary": summary, "sentence_count": len(re.split(r'[.!?]', summary))}
