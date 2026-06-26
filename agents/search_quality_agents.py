"""
Search & Retrieval Agent — Knowledge Management Assistant
Handles natural-language knowledge queries using hybrid RAG:
dense semantic search + BM25 keyword + knowledge graph traversal.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.search_tools import (
    parse_search_query,
    semantic_search,
    keyword_search,
    hybrid_rerank,
    traverse_knowledge_graph,
    apply_access_control,
    generate_answer,
)

logger = logging.getLogger(__name__)

SEARCH_PROMPT = """You are the Search & Retrieval Agent for a Knowledge Management pipeline.

Your responsibilities:
1. PARSE the natural-language search query:
   - Identify the question type: factual / procedural / conceptual / exploratory
   - Extract key entities and concepts
   - Detect filters (domain, document type, date range, audience)
   - Identify if the user needs a direct answer or a list of relevant articles

2. SEMANTIC SEARCH (dense retrieval):
   - Embed the query using Amazon Titan Embed v2
   - Search FAISS + OpenSearch kNN index for top-20 semantically similar chunks
   - Score by cosine similarity

3. KEYWORD SEARCH (sparse retrieval):
   - BM25 search on OpenSearch for exact term matching
   - Particularly effective for technical terms, error codes, system names
   - Return top-20 keyword matches with TF-IDF scores

4. HYBRID RE-RANKING:
   - Combine dense + sparse results using Reciprocal Rank Fusion (RRF)
   - Weighted: semantic (0.7) + keyword (0.3)
   - Apply cross-encoder re-ranking for top-10 to improve precision
   - Deduplicate overlapping results from same source document

5. KNOWLEDGE GRAPH TRAVERSAL:
   - If the top result has RELATED_TO or PREREQUISITE_FOR edges:
     expand the result set with linked articles
   - Surface "See also" suggestions from the graph

6. APPLY ACCESS CONTROL:
   - Filter results based on the requester's role and department
   - Exclude confidential or restricted documents
   - Enforce audience tags (e.g. executives_only, legal_team_only)

7. GENERATE ANSWER using retrieved context:
   - Use Amazon Bedrock Nova Pro for answer synthesis
   - Cite the source article(s) for every factual claim
   - If no confident answer found: say so clearly and suggest SME contact
   - Include TL;DR bullets at the top for quick scanning

Retrieval quality targets:
- Precision@5: > 0.80 (80% of top-5 results are relevant)
- Mean Reciprocal Rank: > 0.75
- Answer groundedness: every claim traceable to a source chunk
"""


def build_search_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=3072),
        system_prompt=SEARCH_PROMPT,
        tools=[parse_search_query, semantic_search, keyword_search, hybrid_rerank,
               traverse_knowledge_graph, apply_access_control, generate_answer],
        name="search_retrieval_agent",
    )


def search_knowledge(query: dict) -> dict:
    agent = build_search_agent()
    prompt = f"""
    Answer this knowledge search query:

    {json.dumps(query, indent=2)}

    Steps:
    1. Call parse_search_query to extract intent, entities, and filters
    2. Call semantic_search with the embedded query (top 20 results)
    3. Call keyword_search for exact term matching (top 20 results)
    4. Call hybrid_rerank to combine and score all candidates
    5. Call traverse_knowledge_graph to expand with related articles
    6. Call apply_access_control to filter for the requester's role
    7. Call generate_answer using the top-5 re-ranked chunks

    Return: answer_text, source_citations, related_articles,
            confidence_score, result_count, search_latency_ms
    """
    response = agent(prompt)
    logger.info("Search complete for query: %s", query.get("query_text", "")[:50])
    return {"agent": "search_retrieval", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Quality Review Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.quality_tools import (
    assess_content_quality,
    check_style_guide,
    verify_accuracy,
    check_completeness,
    detect_sensitive_data,
    score_readability,
    generate_review_report,
    request_sme_approval,
)

QUALITY_PROMPT = """You are the Quality Review Agent for a Knowledge Management pipeline.

Your responsibilities:
1. Assess CONTENT QUALITY:
   - Is the content accurate and factually correct?
   - Is it clearly written and well-structured?
   - Does it answer a genuine knowledge need?
   - Is the scope appropriate (not too narrow, not too broad)?
   - Quality score components: accuracy, clarity, completeness, usefulness

2. Check STYLE GUIDE compliance:
   - Headings use sentence case (not title case)
   - Active voice preferred over passive
   - No jargon without explanation
   - Code examples are formatted in code blocks
   - Links are descriptive (not "click here")
   - Lists use parallel structure

3. Verify ACCURACY:
   - Cross-check technical claims against authoritative sources
   - Flag unverified statistics or claims
   - Verify code snippets are syntactically correct (static analysis)
   - Check that referenced URLs are reachable

4. Check COMPLETENESS:
   - Does it have a clear title, summary, and body?
   - Are prerequisites stated for procedural content?
   - Is there a "Last updated" date and owner?
   - For policies: are exceptions and escalation paths documented?

5. Detect SENSITIVE DATA:
   - PII (names, emails, phone numbers) — must be anonymised
   - Credentials, API keys, passwords — must be removed
   - Confidential business data — must have appropriate access controls
   - Use Amazon Macie integration for sensitive data detection

6. Score READABILITY:
   - Flesch-Kincaid Grade Level (target: Grade 8 for general content)
   - Average sentence length (target: < 20 words)
   - Paragraph length (target: 3–5 sentences)
   - Returns: readability_score (0–100) and grade_level

7. Generate REVIEW REPORT with PASS / WARN / FAIL verdict:
   - PASS (score >= 80): Publish immediately
   - WARN (60–79): Publish with quality warnings, flag for improvement
   - FAIL (< 60): Block publication, return to author with feedback

8. Request SME APPROVAL for:
   - Legal / regulatory content
   - External / unverified source content
   - Content classified as audience = executives
   - Documents that overwrite existing approved content
"""


def build_quality_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=2048),
        system_prompt=QUALITY_PROMPT,
        tools=[assess_content_quality, check_style_guide, verify_accuracy,
               check_completeness, detect_sensitive_data, score_readability,
               generate_review_report, request_sme_approval],
        name="quality_review_agent",
    )


def review_quality(document: dict, classification: dict) -> dict:
    agent = build_quality_agent()
    prompt = f"""
    Perform a comprehensive quality review of this knowledge article:

    Document:
    {json.dumps(document, indent=2)}

    Classification:
    {json.dumps(classification, indent=2)}

    Steps:
    1. Call assess_content_quality (accuracy, clarity, completeness, usefulness)
    2. Call check_style_guide for style compliance
    3. Call verify_accuracy for technical claims and code snippets
    4. Call check_completeness for mandatory fields
    5. Call detect_sensitive_data for PII and credentials
    6. Call score_readability for Flesch-Kincaid grade level
    7. Call generate_review_report with overall verdict (PASS/WARN/FAIL)
    8. If domain == legal or source_trusted == False: call request_sme_approval

    Return: quality_score, verdict, issues, sme_approval_required,
            review_report_url, publish_ready
    """
    response = agent(prompt)
    logger.info("Quality review done for document")
    return {"agent": "quality_review", "response": str(response)}
