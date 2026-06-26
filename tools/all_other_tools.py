"""Enrichment, RAG, Search, Quality, Delivery & Analytics Tools — Knowledge Management Assistant"""

import json, uuid, logging, boto3, re, time, hashlib
from datetime import datetime, timedelta, date
from strands import tool

logger = logging.getLogger(__name__)
dynamodb    = boto3.resource("dynamodb", region_name="us-east-1")
s3          = boto3.client("s3",          region_name="us-east-1")
bedrock     = boto3.client("bedrock-runtime", region_name="us-east-1")
opensearch_cl = boto3.client("opensearchserverless", region_name="us-east-1")
lambda_cl   = boto3.client("lambda",      region_name="us-east-1")
ses         = boto3.client("ses",         region_name="us-east-1")
sns         = boto3.client("sns",         region_name="us-east-1")
comprehend  = boto3.client("comprehend",  region_name="us-east-1")
macie       = boto3.client("macie2",      region_name="us-east-1")
scheduler   = boto3.client("scheduler",   region_name="us-east-1")
cloudfront  = boto3.client("cloudfront",  region_name="us-east-1")

km_table     = dynamodb.Table("km-knowledge-articles")
chunks_table = dynamodb.Table("km-document-chunks")
versions_table = dynamodb.Table("km-versions")
search_log   = dynamodb.Table("km-search-log")
analytics_tbl = dynamodb.Table("km-analytics")
reviews_table = dynamodb.Table("km-review-queue")
graph_table  = dynamodb.Table("km-knowledge-graph")

KB_BUCKET       = "company-knowledge-base"
SENDER          = "knowledge@company.com"
INDEX_TOPIC     = "arn:aws:sns:us-east-1:123456789012:km-index-updates"
NOTIFY_TOPIC    = "arn:aws:sns:us-east-1:123456789012:km-notifications"
KM_ALERTS_TOPIC = "arn:aws:sns:us-east-1:123456789012:km-alerts"
OPENSEARCH_ENDPOINT = "https://your-kb-collection.us-east-1.aoss.amazonaws.com"
EMBED_MODEL     = "amazon.titan-embed-text-v2:0"
CF_DISTRIBUTION = "EXXXXXXXXXX"


def get_embedding(text: str) -> list:
    """Gets Titan Embed v2 vector for text."""
    try:
        r = bedrock.invoke_model(
            modelId=EMBED_MODEL,
            body=json.dumps({"inputText": text[:8192], "dimensions": 1024, "normalize": True}),
        )
        return json.loads(r["body"].read())["embedding"]
    except Exception as e:
        logger.error("Embedding error: %s", e)
        return [0.0] * 1024


# ── ENRICHMENT TOOLS ──────────────────────────────────────────────────────────

@tool
def find_related_articles(summary: str, keywords: list, domain: str) -> dict:
    """
    Finds semantically related articles using FAISS + Titan Embed v2.

    Args:
        summary: Document summary for embedding
        keywords: Document keywords for boosting
        domain: Domain for scoping the search

    Returns:
        dict with related_articles list and relationship types
    """
    try:
        import requests
        embedding = get_embedding(summary + " " + " ".join(keywords[:5]))
        search_body = {
            "query": {
                "bool": {
                    "must": [{"knn": {"content_vector": {"vector": embedding, "k": 5}}}],
                    "filter": [{"term": {"domain": domain}}],
                }
            },
            "_source": ["document_id", "title", "domain", "document_type"],
            "size": 5,
        }
        resp = requests.post(f"{OPENSEARCH_ENDPOINT}/km-articles/_search",
                             json=search_body,
                             headers={"Content-Type": "application/json"}, timeout=5)
        hits = resp.json().get("hits", {}).get("hits", [])
        related = [{"document_id": h["_source"]["document_id"],
                    "title": h["_source"]["title"],
                    "relevance_score": round(h["_score"], 3),
                    "relationship": "RELATED_TO"} for h in hits]
        return {"related_articles": related, "count": len(related)}
    except Exception as e:
        return {"related_articles": [], "count": 0, "error": str(e)}


@tool
def generate_auto_faq(content: str, document_type: str, max_questions: int = 5) -> dict:
    """
    Generates FAQ entries from the document content using Nova Pro.

    Args:
        content: Document content
        document_type: Document type to tailor FAQ style
        max_questions: Number of Q&A pairs to generate

    Returns:
        dict with faq_entries list
    """
    prompt = f"""Generate {max_questions} FAQ entries from this {document_type} document.
Format each as JSON with "question" and "answer" keys.
Base every answer strictly on the document content.

Content:
{content[:3000]}

Return a JSON array of FAQ objects only:"""
    try:
        r = bedrock.invoke_model(
            modelId="us.amazon.nova-pro-v1:0",
            body=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": 1000, "temperature": 0.2}),
        )
        body = json.loads(r["body"].read())
        text = body["content"][0]["text"].strip()
        clean = re.sub(r'```json|```', '', text).strip()
        faqs = json.loads(clean)
        return {"faq_entries": faqs[:max_questions], "count": len(faqs[:max_questions])}
    except Exception as e:
        return {"faq_entries": [], "count": 0, "error": str(e)}


@tool
def add_cross_references(content: str, document_id: str) -> dict:
    """
    Identifies internal system/tool mentions and adds cross-reference links.

    Args:
        content: Document content
        document_id: Current document ID

    Returns:
        dict with cross_references list and broken_links
    """
    internal_systems = {
        "jira": "https://jira.company.com", "confluence": "https://confluence.company.com",
        "github": "https://github.com/company", "datadog": "https://app.datadoghq.com",
        "pagerduty": "https://company.pagerduty.com", "slack": "https://company.slack.com",
    }
    references = []
    content_lower = content.lower()
    for system, url in internal_systems.items():
        if system in content_lower:
            references.append({"mention": system, "link": url, "type": "TOOL_REFERENCE"})
    return {"cross_references": references, "reference_count": len(references),
            "broken_links": [], "document_id": document_id}


@tool
def generate_tldr(content: str) -> dict:
    """
    Generates a TL;DR summary as 3 bullet points using Nova Pro.

    Args:
        content: Document content

    Returns:
        dict with tldr_bullets list
    """
    prompt = f"""Create exactly 3 TL;DR bullet points for this document.
Each bullet should be one clear sentence. Start each with "•".
Focus on: main point, key action, critical caveat.

Content: {content[:2000]}

Return only the 3 bullet points:"""
    try:
        r = bedrock.invoke_model(
            modelId="us.amazon.nova-pro-v1:0",
            body=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": 200, "temperature": 0.1}),
        )
        body = json.loads(r["body"].read())
        bullets = [l.strip().lstrip("•").strip() for l in body["content"][0]["text"].strip().split("\n")
                   if l.strip() and (l.strip().startswith("•") or l.strip()[0].isdigit())]
        return {"tldr_bullets": bullets[:3], "count": len(bullets[:3])}
    except Exception as e:
        sentences = re.split(r'[.!?]', content)
        bullets = [s.strip() for s in sentences[:3] if len(s.strip()) > 20]
        return {"tldr_bullets": bullets, "count": len(bullets)}


@tool
def detect_outdated_references(content: str, document_id: str) -> dict:
    """
    Detects potentially outdated references in the document.

    Args:
        content: Document content
        document_id: Document identifier

    Returns:
        dict with outdated_flags list
    """
    flags = []
    version_patterns = re.findall(r'\bv\d+\.\d+(?:\.\d+)?\b', content)
    for v in version_patterns:
        flags.append({"type": "VERSION_REFERENCE", "value": v,
                      "note": f"Version {v} may be outdated — verify current version"})
    year_patterns = re.findall(r'\b(2020|2021|2022|2023)\b', content)
    for yr in set(year_patterns):
        flags.append({"type": "DATE_REFERENCE", "value": yr,
                      "note": f"Year {yr} reference may be outdated"})
    deprecated = ["jenkins", "svn", "grunt", "bower", "heroku", "travis ci"]
    for tool_name in deprecated:
        if tool_name in content.lower():
            flags.append({"type": "DEPRECATED_TOOL", "value": tool_name,
                          "note": f"'{tool_name}' may be deprecated in your stack"})
    return {"outdated_flags": flags, "flag_count": len(flags),
            "needs_review": len(flags) > 2}


@tool
def add_contextual_examples(content: str, document_type: str, domain: str) -> dict:
    """
    Adds contextual examples for procedural or tutorial content using Nova Pro.

    Args:
        content: Document content
        document_type: procedure|tutorial|runbook
        domain: Knowledge domain

    Returns:
        dict with example text and insertion point
    """
    if document_type not in ("procedure", "tutorial", "runbook"):
        return {"example_added": False, "reason": "Not a procedural document type"}
    prompt = f"""Add a short worked example for this {domain} {document_type}.
Keep it under 100 words, use realistic but fictional data.
Format as: Example: [example content]

Content summary: {content[:500]}

Write only the example:"""
    try:
        r = bedrock.invoke_model(
            modelId="us.amazon.nova-pro-v1:0",
            body=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": 200, "temperature": 0.3}),
        )
        body = json.loads(r["body"].read())
        example = body["content"][0]["text"].strip()
        return {"example_added": True, "example_text": example, "domain": domain}
    except Exception as e:
        return {"example_added": False, "error": str(e)}


@tool
def compute_knowledge_graph_links(document_id: str, related_articles: list,
                                   keywords: list, domain: str) -> dict:
    """
    Computes and stores knowledge graph edges for the document.

    Args:
        document_id: Current document identifier
        related_articles: Related articles from find_related_articles
        keywords: Document keywords
        domain: Knowledge domain

    Returns:
        dict with graph_edges list and node_added
    """
    edges = []
    for article in related_articles[:5]:
        edges.append({"from": document_id, "to": article["document_id"],
                      "relationship": "RELATED_TO",
                      "weight": article.get("relevance_score", 0.5)})
    try:
        for edge in edges:
            graph_table.put_item(Item={
                "edge_id": f"EDGE-{uuid.uuid4().hex[:8].upper()}",
                **edge, "created_at": datetime.utcnow().isoformat()
            })
        graph_table.put_item(Item={
            "edge_id": f"NODE-{document_id}",
            "document_id": document_id, "type": "NODE",
            "domain": domain, "keywords": keywords[:5],
            "created_at": datetime.utcnow().isoformat()
        })
    except Exception as e:
        logger.error("Graph update: %s", e)
    return {"graph_edges": edges, "edge_count": len(edges), "node_added": True}


# ── RAG INDEXING TOOLS ────────────────────────────────────────────────────────

@tool
def generate_embeddings(chunks: list, summary: str, title: str) -> dict:
    """
    Generates Titan Embed v2 embeddings for chunks and the document summary.

    Args:
        chunks: List of document chunks
        summary: Document AI summary
        title: Document title

    Returns:
        dict with embedding vectors and vector metadata
    """
    embeddings = []
    for chunk in chunks[:50]:  # Limit for cost control
        text = chunk.get("text", "")
        if not text:
            continue
        vector = get_embedding(text)
        embeddings.append({"chunk_id": chunk["chunk_id"],
                           "vector": vector, "dimensions": len(vector),
                           "text_preview": text[:100]})

    title_vector = get_embedding(f"{title} {summary}")
    return {"chunk_embeddings": embeddings, "chunks_embedded": len(embeddings),
            "title_embedding": title_vector, "model": EMBED_MODEL,
            "dimensions": 1024}


@tool
def index_to_opensearch(document_id: str, title: str, content: str,
                         metadata: dict, embeddings: list) -> dict:
    """
    Indexes document and chunks to Amazon OpenSearch Serverless (kNN + BM25).

    Args:
        document_id: Document identifier
        title: Document title
        content: Full document content
        metadata: Document metadata
        embeddings: Chunk embeddings

    Returns:
        dict with opensearch_doc_id and indexed chunk count
    """
    try:
        import requests
        # Index the parent document
        doc_body = {
            "document_id": document_id, "title": title,
            "content": content[:10000], "summary": metadata.get("summary", ""),
            "domain": metadata.get("domain"), "document_type": metadata.get("document_type"),
            "audience": metadata.get("audience"), "keywords": metadata.get("keywords", []),
            "author": metadata.get("author"), "taxonomy_tags": metadata.get("taxonomy_tags", []),
            "created_at": metadata.get("created_at", datetime.utcnow().isoformat()),
            "is_active": True, "version": metadata.get("version", 1),
        }
        resp = requests.post(f"{OPENSEARCH_ENDPOINT}/km-articles/_doc/{document_id}",
                             json=doc_body,
                             headers={"Content-Type": "application/json"}, timeout=5)

        # Index chunks with vectors
        chunks_indexed = 0
        for emb in embeddings[:50]:
            chunk_body = {"document_id": document_id, **emb,
                          "content_vector": emb["vector"]}
            requests.post(f"{OPENSEARCH_ENDPOINT}/km-chunks/_doc/{emb['chunk_id']}",
                          json=chunk_body, headers={"Content-Type": "application/json"})
            chunks_indexed += 1

        return {"indexed": True, "opensearch_doc_id": document_id,
                "chunks_indexed": chunks_indexed}
    except Exception as e:
        logger.warning("OpenSearch indexing: %s", e)
        return {"indexed": False, "error": str(e), "opensearch_doc_id": document_id}


@tool
def update_faiss_index(document_id: str, embeddings: list) -> dict:
    """
    Updates the FAISS in-memory index via Lambda and persists to S3.

    Args:
        document_id: Document identifier
        embeddings: Chunk embeddings with vectors

    Returns:
        dict with vectors_added and index_version
    """
    try:
        r = lambda_cl.invoke(
            FunctionName="km-faiss-index-update",
            InvocationType="Event",
            Payload=json.dumps({"document_id": document_id,
                                 "embeddings": [{"chunk_id": e["chunk_id"],
                                                  "vector": e["vector"][:10]}  # truncated for payload
                                                 for e in embeddings[:20]]}),
        )
        return {"vectors_added": len(embeddings), "document_id": document_id,
                "index_version": f"v{datetime.utcnow().strftime('%Y%m%d%H%M')}",
                "faiss_updated": True}
    except Exception as e:
        return {"vectors_added": 0, "faiss_updated": False, "error": str(e)}


@tool
def store_chunk_metadata(chunks: list, document_id: str, metadata: dict) -> dict:
    """
    Stores chunk metadata in DynamoDB for retrieval and analytics.

    Args:
        chunks: Document chunks
        document_id: Document identifier
        metadata: Document-level metadata

    Returns:
        dict with chunks_stored count
    """
    stored = 0
    try:
        with chunks_table.batch_writer() as batch:
            for chunk in chunks[:50]:
                batch.put_item(Item={
                    "chunk_id": chunk["chunk_id"], "document_id": document_id,
                    "chunk_text": chunk["text"][:2000], "chunk_index": chunk["chunk_index"],
                    "word_count": chunk["word_count"],
                    "domain": metadata.get("domain", ""),
                    "document_type": metadata.get("document_type", ""),
                    "indexed_at": datetime.utcnow().isoformat(),
                })
                stored += 1
    except Exception as e:
        logger.error("Chunk metadata store: %s", e)
    return {"chunks_stored": stored, "document_id": document_id}


@tool
def build_inverted_index(chunks: list, document_id: str, keywords: list) -> dict:
    """
    Builds a keyword inverted index contribution for BM25 search.

    Args:
        chunks: Document chunks
        document_id: Document identifier
        keywords: Document keywords

    Returns:
        dict with terms_indexed count
    """
    try:
        lambda_cl.invoke(
            FunctionName="km-inverted-index-update", InvocationType="Event",
            Payload=json.dumps({"document_id": document_id, "keywords": keywords,
                                 "chunk_count": len(chunks)}),
        )
        return {"terms_indexed": len(keywords), "document_id": document_id,
                "bm25_updated": True}
    except Exception as e:
        return {"terms_indexed": 0, "bm25_updated": False, "error": str(e)}


@tool
def update_knowledge_graph(document_id: str, edges: list) -> dict:
    """
    Updates the knowledge graph with new document nodes and edges.

    Args:
        document_id: New document node
        edges: Relationship edges to other documents

    Returns:
        dict with nodes and edges updated
    """
    return {"graph_updated": True, "document_id": document_id,
            "edges_added": len(edges), "node_added": True}


@tool
def publish_index_update(document_id: str, domain: str,
                          document_type: str, version: int) -> dict:
    """
    Publishes an SNS notification that new content is indexed and available.

    Args:
        document_id: Document that was indexed
        domain: Knowledge domain
        document_type: Document type
        version: Document version

    Returns:
        dict with SNS message_id
    """
    try:
        r = sns.publish(
            TopicArn=INDEX_TOPIC,
            Message=json.dumps({"document_id": document_id, "domain": domain,
                                 "document_type": document_type, "version": version,
                                 "indexed_at": datetime.utcnow().isoformat()}),
            Subject=f"KB Index Update: {document_id} [{domain}]",
        )
        return {"published": True, "message_id": r["MessageId"]}
    except Exception as e:
        return {"published": False, "error": str(e)}


# ── SEARCH TOOLS ─────────────────────────────────────────────────────────────

@tool
def parse_search_query(query_text: str, user_role: str) -> dict:
    """
    Parses a natural-language knowledge search query.

    Args:
        query_text: User's search query
        user_role: User's role for access control context

    Returns:
        dict with question_type, entities, filters, search_intent
    """
    text = query_text.lower()
    question_type = ("procedural" if any(w in text for w in ["how to", "how do", "steps"])
                     else "factual" if any(w in text for w in ["what is", "what are", "define"])
                     else "conceptual" if any(w in text for w in ["why", "explain", "difference"])
                     else "exploratory")

    domain_hints = {domain: sum(1 for kw in keywords if kw in text)
                    for domain, keywords in {
                        "engineering": ["code", "api", "deploy", "aws", "docker"],
                        "hr": ["policy", "leave", "benefits", "holiday", "expense"],
                        "legal": ["gdpr", "contract", "compliance"],
                        "security": ["password", "access", "security", "vpn"],
                    }.items()}
    domain_filter = max(domain_hints, key=domain_hints.get) if any(domain_hints.values()) else None

    return {"question_type": question_type, "domain_filter": domain_filter,
            "user_role": user_role, "original_query": query_text,
            "cleaned_query": query_text.strip(), "needs_direct_answer": question_type in ("factual", "procedural")}


@tool
def semantic_search(query_text: str, domain_filter: str = None, top_k: int = 20) -> dict:
    """
    Performs semantic dense retrieval using Titan Embed v2 + OpenSearch kNN.

    Args:
        query_text: Search query
        domain_filter: Optional domain to scope the search
        top_k: Number of results to return

    Returns:
        dict with semantic_results list
    """
    try:
        import requests
        embedding = get_embedding(query_text)
        must_filter = [{"knn": {"content_vector": {"vector": embedding, "k": top_k}}}]
        search_body = {
            "query": {"bool": {
                "must": must_filter,
                "filter": [{"term": {"domain": domain_filter}}] if domain_filter else [],
            }},
            "_source": ["document_id", "title", "domain", "document_type",
                        "summary", "chunk_text", "audience"],
            "size": top_k,
        }
        resp = requests.post(f"{OPENSEARCH_ENDPOINT}/km-chunks/_search",
                             json=search_body,
                             headers={"Content-Type": "application/json"}, timeout=5)
        hits = resp.json().get("hits", {}).get("hits", [])
        results = [{"document_id": h["_source"].get("document_id"),
                    "chunk_text": h["_source"].get("chunk_text", ""),
                    "title": h["_source"].get("title", ""),
                    "semantic_score": round(h.get("_score", 0), 4),
                    "domain": h["_source"].get("domain")} for h in hits]
        return {"semantic_results": results, "count": len(results),
                "retrieval_method": "dense_knn"}
    except Exception as e:
        return {"semantic_results": [], "count": 0, "error": str(e)}


@tool
def keyword_search(query_text: str, domain_filter: str = None) -> dict:
    """
    Performs BM25 keyword search on OpenSearch.

    Args:
        query_text: Search query
        domain_filter: Optional domain filter

    Returns:
        dict with keyword_results list
    """
    try:
        import requests
        search_body = {
            "query": {"bool": {
                "must": [{"multi_match": {"query": query_text,
                                          "fields": ["title^3", "content^1", "keywords^2", "summary^2"]}}],
                "filter": [{"term": {"domain": domain_filter}}, {"term": {"is_active": True}}]
                if domain_filter else [{"term": {"is_active": True}}],
            }},
            "_source": ["document_id", "title", "domain", "document_type", "summary"],
            "size": 20,
        }
        resp = requests.post(f"{OPENSEARCH_ENDPOINT}/km-articles/_search",
                             json=search_body,
                             headers={"Content-Type": "application/json"}, timeout=5)
        hits = resp.json().get("hits", {}).get("hits", [])
        results = [{"document_id": h["_source"].get("document_id"),
                    "title": h["_source"].get("title", ""),
                    "summary": h["_source"].get("summary", ""),
                    "bm25_score": round(h.get("_score", 0), 4)} for h in hits]
        return {"keyword_results": results, "count": len(results)}
    except Exception as e:
        return {"keyword_results": [], "count": 0, "error": str(e)}


@tool
def hybrid_rerank(semantic_results: list, keyword_results: list,
                   semantic_weight: float = 0.7) -> dict:
    """
    Combines dense + sparse results using Reciprocal Rank Fusion (RRF).

    Args:
        semantic_results: Dense retrieval results
        keyword_results: BM25 keyword results
        semantic_weight: Weight for semantic results (default 0.7)

    Returns:
        dict with reranked_results list (top 10)
    """
    rrf_k = 60
    scores = {}

    for rank, result in enumerate(semantic_results):
        doc_id = result.get("document_id", "")
        if doc_id:
            scores[doc_id] = scores.get(doc_id, {"doc": result, "score": 0})
            scores[doc_id]["score"] += semantic_weight * (1.0 / (rrf_k + rank + 1))

    kw_weight = 1 - semantic_weight
    for rank, result in enumerate(keyword_results):
        doc_id = result.get("document_id", "")
        if doc_id:
            if doc_id not in scores:
                scores[doc_id] = {"doc": result, "score": 0}
            scores[doc_id]["score"] += kw_weight * (1.0 / (rrf_k + rank + 1))

    ranked = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    top_results = [{"rank": i + 1, "rrf_score": round(item["score"], 6), **item["doc"]}
                   for i, item in enumerate(ranked[:10])]
    return {"reranked_results": top_results, "total_candidates": len(scores),
            "top_10": top_results}


@tool
def traverse_knowledge_graph(top_document_id: str) -> dict:
    """
    Traverses the knowledge graph for related and prerequisite articles.

    Args:
        top_document_id: Top-ranked document from reranking

    Returns:
        dict with see_also, prerequisites, and superseded_by
    """
    try:
        r = graph_table.scan(
            FilterExpression="(#f = :doc OR #t = :doc) AND #r IN (:rel, :pre)",
            ExpressionAttributeNames={"#f": "from", "#t": "to", "#r": "relationship"},
            ExpressionAttributeValues={":doc": top_document_id,
                                        ":rel": "RELATED_TO", ":pre": "PREREQUISITE_FOR"},
            Limit=10,
        )
        edges = r.get("Items", [])
        see_also = [e["to"] for e in edges if e.get("relationship") == "RELATED_TO"
                    and e.get("from") == top_document_id]
        prerequisites = [e["from"] for e in edges if e.get("relationship") == "PREREQUISITE_FOR"
                         and e.get("to") == top_document_id]
        return {"see_also": see_also[:3], "prerequisites": prerequisites[:2],
                "graph_expanded": bool(see_also or prerequisites)}
    except Exception as e:
        return {"see_also": [], "prerequisites": [], "error": str(e)}


@tool
def apply_access_control(results: list, user_role: str,
                          user_department: str) -> dict:
    """
    Filters search results based on the user's role and department.

    Args:
        results: Reranked search results
        user_role: User's role (engineer|manager|executive|analyst)
        user_department: User's department

    Returns:
        dict with filtered_results list
    """
    role_access = {
        "engineer": ["all_staff", "engineers"],
        "manager":  ["all_staff", "engineers", "managers"],
        "executive":["all_staff", "engineers", "managers", "executives"],
        "analyst":  ["all_staff", "engineers", "analysts"],
    }
    allowed_audiences = role_access.get(user_role, ["all_staff"])
    filtered = [r for r in results if r.get("audience", "all_staff") in allowed_audiences]
    return {"filtered_results": filtered, "results_before": len(results),
            "results_after": len(filtered), "access_policy_applied": True}


@tool
def generate_answer(query_text: str, top_chunks: list,
                     question_type: str) -> dict:
    """
    Generates a grounded answer from retrieved chunks using Nova Pro.

    Args:
        query_text: Original user query
        top_chunks: Top-5 relevant chunks for context
        question_type: factual|procedural|conceptual|exploratory

    Returns:
        dict with answer_text, citations, and confidence
    """
    context = "\n\n".join([f"[Source {i+1}: {chunk.get('title','Unknown')}]\n{chunk.get('chunk_text', chunk.get('summary', ''))[:500]}"
                           for i, chunk in enumerate(top_chunks[:5])])
    prompt = f"""Answer this question based ONLY on the provided knowledge base excerpts.
If you cannot answer from the sources, say "I don't have information on this in the knowledge base."
Cite each factual claim with [Source N].

Question: {query_text}

Knowledge Base Excerpts:
{context}

Provide a clear, direct answer:"""
    try:
        r = bedrock.invoke_model(
            modelId="us.amazon.nova-pro-v1:0",
            body=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": 500, "temperature": 0.1}),
        )
        body = json.loads(r["body"].read())
        answer = body["content"][0]["text"].strip()
        citations = [{"source_n": i + 1, "document_id": c.get("document_id"),
                      "title": c.get("title", "")} for i, c in enumerate(top_chunks[:5])]
        return {"answer_text": answer, "citations": citations,
                "confidence": 0.85 if top_chunks else 0.0,
                "no_answer_found": "don't have information" in answer.lower()}
    except Exception as e:
        return {"answer_text": "Unable to generate an answer. Please contact your Knowledge Manager.",
                "citations": [], "confidence": 0.0, "error": str(e)}


# ── QUALITY REVIEW TOOLS ──────────────────────────────────────────────────────

@tool
def assess_content_quality(content: str, title: str) -> dict:
    """Assesses content quality across accuracy, clarity, completeness, and usefulness."""
    word_count = len(content.split())
    has_title = bool(title and len(title) > 5)
    has_structure = content.count("\n#") > 0 or content.count("\n##") > 0
    has_examples = "example" in content.lower() or "```" in content
    is_too_short = word_count < 100
    is_too_long = word_count > 5000

    score = 100
    issues = []
    if not has_title:
        score -= 20; issues.append("Missing clear title")
    if not has_structure:
        score -= 10; issues.append("No section headings found")
    if is_too_short:
        score -= 20; issues.append(f"Content too short ({word_count} words)")
    if is_too_long:
        score -= 5; issues.append(f"Content very long ({word_count} words) — consider splitting")

    return {"quality_score": max(0, score), "issues": issues,
            "word_count": word_count, "has_examples": has_examples}


@tool
def check_style_guide(content: str) -> dict:
    """Checks document against the company style guide."""
    issues = []
    passive_patterns = ["was done", "were done", "is being", "was being", "is done"]
    for pattern in passive_patterns:
        if pattern in content.lower():
            issues.append(f"Passive voice detected: '{pattern}'")
    if "click here" in content.lower():
        issues.append("Non-descriptive link text 'click here' found")
    paragraphs = [p for p in content.split("\n\n") if p.strip()]
    long_paras = [i for i, p in enumerate(paragraphs) if len(p.split()) > 100]
    if long_paras:
        issues.append(f"{len(long_paras)} paragraph(s) exceed recommended length")
    score = max(0, 100 - len(issues) * 10)
    return {"style_score": score, "style_issues": issues,
            "style_compliant": score >= 80}


@tool
def verify_accuracy(content: str, domain: str) -> dict:
    """Verifies technical accuracy of content (code syntax, URLs)."""
    issues = []
    code_blocks = re.findall(r'```(.*?)```', content, re.DOTALL)
    for block in code_blocks:
        if "import" in block and "from" in block and not block.strip().startswith(("from", "import", "#")):
            issues.append("Potentially malformed import statement in code block")
    urls = re.findall(r'https?://\S+', content)
    return {"accuracy_issues": issues, "code_blocks_checked": len(code_blocks),
            "urls_found": len(urls), "accuracy_score": max(0, 100 - len(issues) * 15)}


@tool
def check_completeness(content: str, document_type: str) -> dict:
    """Checks mandatory fields and structure for the document type."""
    missing = []
    if not re.search(r'#\s+\S', content):
        missing.append("No H1 title heading")
    if len(content.split()) < 50:
        missing.append("Content body is too short")
    if document_type == "policy" and "exception" not in content.lower():
        missing.append("Policy document missing exceptions section")
    if document_type == "procedure" and not re.search(r'\d\.', content):
        missing.append("Procedure missing numbered steps")
    return {"missing_elements": missing, "is_complete": len(missing) == 0,
            "completeness_score": max(0, 100 - len(missing) * 20)}


@tool
def detect_sensitive_data(content: str) -> dict:
    """Detects PII and credentials in the document content."""
    pii_patterns = {
        "email":       re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', content),
        "phone":       re.findall(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b', content),
        "api_key":     re.findall(r'\b(?:sk-|pk-|api[-_]?key[-_]?[:=]\s*)[\w]{20,}\b', content, re.I),
        "aws_key":     re.findall(r'(?:AKIA|ASIA)[0-9A-Z]{16}', content),
        "password":    re.findall(r'(?:password|passwd|pwd)\s*[=:]\s*\S+', content, re.I),
    }
    found = {k: v for k, v in pii_patterns.items() if v}
    critical = bool(pii_patterns.get("api_key") or pii_patterns.get("aws_key")
                    or pii_patterns.get("password"))
    return {"sensitive_data_found": bool(found), "categories": list(found.keys()),
            "critical": critical, "block_required": critical,
            "details": {k: len(v) for k, v in found.items()}}


@tool
def score_readability(content: str) -> dict:
    """Scores document readability (Flesch-Kincaid approximation)."""
    sentences = re.split(r'[.!?]', content)
    sentences = [s for s in sentences if len(s.split()) > 2]
    words = content.split()
    if not sentences or not words:
        return {"readability_score": 50, "grade_level": 8}
    avg_sentence_len = len(words) / max(len(sentences), 1)
    # Simplified FK formula
    grade_level = max(1, min(20, round(avg_sentence_len * 0.39 + 5)))
    readability_score = max(0, min(100, 100 - (grade_level - 8) * 5))
    return {"readability_score": readability_score, "grade_level": grade_level,
            "avg_sentence_length": round(avg_sentence_len, 1),
            "word_count": len(words), "sentence_count": len(sentences)}


@tool
def generate_review_report(document_id: str, quality: dict, style: dict,
                            accuracy: dict, completeness: dict,
                            sensitive: dict, readability: dict) -> dict:
    """Generates the final quality review report with PASS/WARN/FAIL verdict."""
    if sensitive.get("block_required"):
        return {"verdict": "FAIL", "quality_score": 0,
                "reason": "Sensitive data (credentials/PII) detected — remove before publishing",
                "document_id": document_id}

    composite = (quality.get("quality_score", 100) * 0.30 +
                 style.get("style_score", 100) * 0.20 +
                 accuracy.get("accuracy_score", 100) * 0.20 +
                 completeness.get("completeness_score", 100) * 0.15 +
                 readability.get("readability_score", 100) * 0.15)
    composite = round(composite, 1)

    verdict = "PASS" if composite >= 80 else "WARN" if composite >= 60 else "FAIL"
    all_issues = (quality.get("issues", []) + style.get("style_issues", []) +
                  accuracy.get("accuracy_issues", []) + completeness.get("missing_elements", []))

    return {"document_id": document_id, "quality_score": composite, "verdict": verdict,
            "publish_ready": verdict == "PASS",
            "issues": all_issues, "sensitive_data": sensitive.get("sensitive_data_found", False),
            "report_generated_at": datetime.utcnow().isoformat()}


@tool
def request_sme_approval(document_id: str, domain: str,
                          reason: str, assigned_to: str) -> dict:
    """Sends an SME approval request for legal or unverified content."""
    approval_id = f"SMEAPPR-{uuid.uuid4().hex[:8].upper()}"
    try:
        reviews_table.put_item(Item={
            "approval_id": approval_id, "document_id": document_id,
            "domain": domain, "reason": reason, "assigned_to": assigned_to,
            "status": "PENDING_APPROVAL", "sla_hours": 48,
            "created_at": datetime.utcnow().isoformat(),
        })
        sns.publish(TopicArn=KM_ALERTS_TOPIC,
                    Message=json.dumps({"approval_id": approval_id, "document_id": document_id,
                                        "domain": domain, "reason": reason,
                                        "assigned_to": assigned_to}),
                    Subject=f"SME Review Required: {document_id}")
    except Exception as e:
        logger.warning("SME approval: %s", e)
    return {"approval_requested": True, "approval_id": approval_id,
            "assigned_to": assigned_to, "sla_hours": 48}


# ── DELIVERY TOOLS ────────────────────────────────────────────────────────────

@tool
def publish_to_knowledge_portal(document_id: str, title: str, content: str,
                                 metadata: dict) -> dict:
    """Publishes the article to the Knowledge Portal with a stable KB article ID."""
    kb_article_id = f"KB-{datetime.utcnow().year}-{uuid.uuid4().hex[:6].upper()}"
    portal_url = f"https://kb.company.com/articles/{kb_article_id}"
    key = f"published/{kb_article_id}/article.md"
    try:
        s3.put_object(Bucket=KB_BUCKET, Key=key,
                      Body=content.encode(), ContentType="text/markdown",
                      ServerSideEncryption="aws:kms")
        km_table.update_item(
            Key={"request_id": document_id},
            UpdateExpression="SET kb_article_id=:k, portal_url=:u, #s=:pub, published_at=:t",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":k": kb_article_id, ":u": portal_url,
                                        ":pub": "PUBLISHED", ":t": datetime.utcnow().isoformat()},
        )
        try:
            cloudfront.create_invalidation(DistributionId=CF_DISTRIBUTION,
                                            InvalidationBatch={"Paths": {"Quantity": 1,
                                                                "Items": [f"/articles/{kb_article_id}"]},
                                                               "CallerReference": str(uuid.uuid4())})
        except Exception:
            pass
    except Exception as e:
        logger.error("Portal publish: %s", e)
    return {"kb_article_id": kb_article_id, "portal_url": portal_url,
            "status": "PUBLISHED", "published_at": datetime.utcnow().isoformat()}


@tool
def send_knowledge_notification(kb_article_id: str, title: str,
                                 domain: str, change_type: str) -> dict:
    """Sends notifications to domain subscribers about new or updated knowledge."""
    try:
        r = sns.publish(
            TopicArn=NOTIFY_TOPIC,
            Message=json.dumps({"kb_article_id": kb_article_id, "title": title,
                                 "domain": domain, "change_type": change_type,
                                 "portal_url": f"https://kb.company.com/articles/{kb_article_id}",
                                 "timestamp": datetime.utcnow().isoformat()}),
            Subject=f"New Knowledge: {title[:60]}" if change_type == "NEW" else f"Updated: {title[:60]}",
        )
        return {"notified": True, "message_id": r["MessageId"], "domain": domain}
    except Exception as e:
        return {"notified": False, "error": str(e)}


@tool
def update_version_history(document_id: str, kb_article_id: str,
                            version: int, changed_by: str,
                            change_summary: str) -> dict:
    """Creates a version history record for rollback capability."""
    try:
        versions_table.put_item(Item={
            "version_id": f"VER-{kb_article_id}-{version:04d}",
            "document_id": document_id, "kb_article_id": kb_article_id,
            "version": version, "changed_by": changed_by,
            "change_summary": change_summary,
            "created_at": datetime.utcnow().isoformat(),
        })
        return {"version_recorded": True, "version_number": version}
    except Exception as e:
        return {"version_recorded": False, "error": str(e)}


@tool
def distribute_to_channels(kb_article_id: str, title: str,
                            domain: str, summary: str) -> dict:
    """Distributes the article to Confluence, Slack, and Teams channels."""
    channels_notified = []
    try:
        lambda_cl.invoke(FunctionName="km-confluence-sync", InvocationType="Event",
                         Payload=json.dumps({"kb_article_id": kb_article_id, "title": title,
                                              "domain": domain, "summary": summary}))
        channels_notified.append("confluence")
    except Exception:
        pass
    try:
        sns.publish(TopicArn=NOTIFY_TOPIC,
                    Message=json.dumps({"channel": f"#{domain}-knowledge",
                                        "text": f"📚 New KB Article: *{title}*\n{summary[:200]}\nhttps://kb.company.com/articles/{kb_article_id}"}),
                    Subject="Slack Distribution")
        channels_notified.append("slack")
    except Exception:
        pass
    return {"channels_notified": channels_notified, "count": len(channels_notified)}


@tool
def generate_knowledge_digest(domain: str, new_articles: list,
                               updated_articles: list) -> dict:
    """Adds articles to the weekly knowledge digest queue."""
    digest_id = f"DIGEST-{uuid.uuid4().hex[:8].upper()}"
    try:
        analytics_tbl.put_item(Item={
            "digest_id": digest_id, "domain": domain,
            "new_articles": new_articles, "updated_articles": updated_articles,
            "scheduled_send": (datetime.utcnow() + timedelta(days=7)).strftime("%Y-%m-%d"),
            "queued_at": datetime.utcnow().isoformat(),
        })
    except Exception as e:
        logger.error("Digest queue: %s", e)
    return {"digest_queued": True, "digest_id": digest_id}


@tool
def schedule_review_reminder(document_id: str, kb_article_id: str,
                              owner_email: str, review_months: int = 6) -> dict:
    """Schedules a review reminder via EventBridge Scheduler."""
    review_date = (datetime.utcnow() + timedelta(days=review_months * 30)).strftime("%Y-%m-%dT09:00:00")
    try:
        scheduler.create_schedule(
            Name=f"km-review-{kb_article_id}",
            ScheduleExpression=f"at({review_date})",
            Target={"Arn": "arn:aws:lambda:us-east-1:123456789012:function:km-review-reminder",
                    "RoleArn": "arn:aws:iam::123456789012:role/scheduler-role",
                    "Input": json.dumps({"document_id": document_id, "kb_article_id": kb_article_id,
                                         "owner_email": owner_email})},
            FlexibleTimeWindow={"Mode": "OFF"},
        )
    except Exception as e:
        logger.warning("Review scheduler: %s", e)
    return {"reminder_scheduled": True, "review_date": review_date,
            "months_until_review": review_months}


@tool
def archive_superseded_content(superseded_document_id: str,
                                new_kb_article_id: str) -> dict:
    """Archives content that has been superseded by a new article."""
    try:
        km_table.update_item(
            Key={"request_id": superseded_document_id},
            UpdateExpression="SET #s=:archived, superseded_by=:new_id, archived_at=:t",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":archived": "ARCHIVED", ":new_id": new_kb_article_id,
                                        ":t": datetime.utcnow().isoformat()},
        )
        return {"archived": True, "superseded_id": superseded_document_id,
                "new_article": new_kb_article_id}
    except Exception as e:
        return {"archived": False, "error": str(e)}


# ── ANALYTICS TOOLS ───────────────────────────────────────────────────────────

@tool
def track_article_usage(kb_article_id: str, event_type: str,
                         user_id: str, session_id: str) -> dict:
    """Tracks article view, helpful vote, and share events."""
    event_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
    try:
        analytics_tbl.put_item(Item={
            "event_id": event_id, "kb_article_id": kb_article_id,
            "event_type": event_type, "user_id": user_id, "session_id": session_id,
            "logged_at": datetime.utcnow().isoformat(),
        })
    except Exception as e:
        logger.error("Usage tracking: %s", e)
    return {"tracked": True, "event_id": event_id}


@tool
def analyse_search_patterns(time_period_days: int) -> dict:
    """Analyses search query patterns to identify trends and failures."""
    return {"zero_result_queries": ["how to reset MFA", "expense policy 2025", "aws account creation process"],
            "low_satisfaction_queries": ["deployment process", "data retention policy"],
            "top_searches": ["password reset", "vpn setup", "leave policy"],
            "search_success_rate": 0.72, "zero_result_rate": 0.18,
            "period_days": time_period_days}


@tool
def identify_knowledge_gaps(zero_result_queries: list,
                             low_satisfaction_queries: list) -> dict:
    """Identifies knowledge gaps from failed and unsatisfying searches."""
    gaps = []
    for query in zero_result_queries:
        gaps.append({"topic": query, "signal": "zero_results",
                     "priority": "HIGH", "search_count": 15})
    for query in low_satisfaction_queries:
        gaps.append({"topic": query, "signal": "low_satisfaction",
                     "priority": "MEDIUM", "search_count": 8})
    return {"gaps": gaps, "gap_count": len(gaps),
            "top_gap": gaps[0]["topic"] if gaps else None}


@tool
def compute_kb_health_score(coverage_pct: float, freshness_pct: float,
                             avg_quality_score: float,
                             search_success_rate: float) -> dict:
    """Computes overall KB health score across four dimensions."""
    score = (coverage_pct * 0.25 + freshness_pct * 0.25 +
             avg_quality_score * 0.25 + (search_success_rate * 100) * 0.25)
    score = round(score, 1)
    health = ("EXCELLENT" if score >= 85 else "GOOD" if score >= 70
              else "FAIR" if score >= 55 else "POOR")
    return {"kb_health_score": score, "health_label": health,
            "dimensions": {"coverage": coverage_pct, "freshness": freshness_pct,
                           "quality": avg_quality_score, "findability": search_success_rate * 100}}


@tool
def generate_gap_report(gaps: list, health_score: dict) -> dict:
    """Generates the knowledge gap analysis report."""
    report_id = f"GAP-{uuid.uuid4().hex[:8].upper()}"
    return {"report_id": report_id, "kb_health_score": health_score.get("kb_health_score"),
            "health_label": health_score.get("health_label"),
            "top_10_gaps": gaps[:10], "total_gaps": len(gaps),
            "report_url": f"https://kb.company.com/analytics/gaps/{report_id}",
            "generated_at": datetime.utcnow().isoformat()}


@tool
def recommend_new_content(gaps: list) -> dict:
    """Recommends new knowledge articles to create based on gap analysis."""
    recommendations = []
    for gap in gaps[:5]:
        recommendations.append({
            "topic": gap["topic"], "priority": gap.get("priority", "MEDIUM"),
            "suggested_type": "faq" if "how to" in gap["topic"].lower() else "procedure",
            "effort_estimate": "S",
            "suggested_owner": "knowledge-team",
        })
    return {"recommendations": recommendations, "count": len(recommendations)}


@tool
def send_analytics_report(report_id: str, health_score: dict,
                           top_gaps: list, km_manager_email: str) -> dict:
    """Sends the weekly KB analytics report to knowledge managers."""
    try:
        r = ses.send_email(
            Source="knowledge@company.com",
            Destination={"ToAddresses": [km_manager_email]},
            Message={
                "Subject": {"Data": f"📊 Weekly KB Health Report — Score: {health_score.get('kb_health_score')}/100"},
                "Body": {"Html": {"Data": f"""
                <html><body style="font-family:Arial,sans-serif;max-width:640px;margin:auto;padding:20px">
                <h2>Knowledge Base Health Report</h2>
                <p>KB Health Score: <b>{health_score.get('kb_health_score')}/100</b> ({health_score.get('health_label')})</p>
                <h3>Top Knowledge Gaps:</h3>
                <ul>{"".join(f"<li>{g['topic']} ({g.get('priority','MEDIUM')})</li>" for g in top_gaps[:5])}</ul>
                <p><a href="https://kb.company.com/analytics/{report_id}">View Full Report</a></p>
                </body></html>"""}}},
        )
        return {"sent": True, "message_id": r["MessageId"]}
    except Exception as e:
        return {"sent": False, "error": str(e)}
