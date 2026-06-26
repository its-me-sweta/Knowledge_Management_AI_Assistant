"""
Enrichment Agent — Knowledge Management Assistant
Enriches knowledge articles with cross-references, related content,
auto-generated FAQs, version tracking, and contextual enhancements.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.enrichment_tools import (
    find_related_articles,
    generate_auto_faq,
    add_cross_references,
    generate_tldr,
    detect_outdated_references,
    add_contextual_examples,
    compute_knowledge_graph_links,
)

logger = logging.getLogger(__name__)

ENRICHMENT_PROMPT = """You are the Enrichment Agent for a Knowledge Management pipeline.

Your responsibilities:
1. Find RELATED ARTICLES in the knowledge base:
   - Semantic search (FAISS + Titan Embed v2) for similar content
   - Return top 5 related articles with relevance scores
   - Distinguish: "See also" (related) vs "Prerequisites" (dependency) vs "Supersedes" (replaces)

2. Generate AUTO FAQ from the document content:
   - Extract 3–5 likely questions a reader would ask
   - Answer each question using content from the article
   - Format as structured Q&A for easy retrieval

3. Add CROSS-REFERENCES to other KB sections:
   - Identify mentions of internal systems, teams, or processes
   - Link to the canonical KB page for each mention
   - Flag broken or missing cross-reference targets

4. Generate a TL;DR SUMMARY (≤ 3 bullet points):
   - The most important takeaway
   - The key action or decision
   - Any critical caveats or exceptions

5. Detect OUTDATED REFERENCES:
   - Tool names, version numbers, URLs, team names that may have changed
   - Flag for review if a referenced tool or system has been deprecated
   - Suggest updates where possible

6. Add CONTEXTUAL EXAMPLES:
   - If the article describes a process, add a worked example
   - If technical, add a code snippet or command example (validated syntax)

7. Compute KNOWLEDGE GRAPH LINKS:
   - Map relationships to other concepts in the knowledge graph
   - Tag with: DEPENDS_ON, RELATED_TO, SUPERSEDES, PREREQUISITE_FOR
   - Store as edges in Neptune (or DynamoDB adjacency list)

Output must preserve all original content — enrichment is additive only.
"""


def build_enrichment_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.3, max_tokens=3072),
        system_prompt=ENRICHMENT_PROMPT,
        tools=[find_related_articles, generate_auto_faq, add_cross_references,
               generate_tldr, detect_outdated_references, add_contextual_examples,
               compute_knowledge_graph_links],
        name="enrichment_agent",
    )


def enrich_document(document: dict, classification: dict) -> dict:
    agent = build_enrichment_agent()
    prompt = f"""
    Enrich this classified knowledge article:

    Document:
    {json.dumps(document, indent=2)}

    Classification:
    {json.dumps(classification, indent=2)}

    Steps:
    1. Call find_related_articles using the summary and keywords
    2. Call generate_auto_faq with 3-5 questions from the content
    3. Call add_cross_references for all internal system/tool mentions
    4. Call generate_tldr with the 3 most important bullets
    5. Call detect_outdated_references for version numbers and tool names
    6. If document_type == procedure or tutorial: call add_contextual_examples
    7. Call compute_knowledge_graph_links to build the knowledge graph

    Return: related_articles, auto_faq, tldr, cross_references,
            outdated_flags, knowledge_graph_edges, enrichment_score
    """
    response = agent(prompt)
    logger.info("Enrichment done for document")
    return {"agent": "enrichment", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# RAG Indexing Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.rag_indexing_tools import (
    generate_embeddings,
    index_to_opensearch,
    update_faiss_index,
    store_chunk_metadata,
    build_inverted_index,
    update_knowledge_graph,
    publish_index_update,
)

RAG_INDEXING_PROMPT = """You are the RAG Indexing Agent for a Knowledge Management pipeline.

Your responsibilities:
1. Generate EMBEDDINGS for each document chunk:
   - Use Amazon Titan Embed v2 (1024-dimensional vectors)
   - Generate embeddings for: full article, each chunk, title + summary
   - Store embeddings in FAISS in-memory index (hot) and S3 (cold storage)

2. Index to Amazon OpenSearch Serverless:
   - Dense vector index (kNN) for semantic search
   - BM25 text index for keyword search
   - Hybrid search: combine dense + sparse with Reciprocal Rank Fusion
   - Index fields: content, title, summary, keywords, domain, type, audience,
                   author, created_at, updated_at, version, is_active

3. Update FAISS index:
   - Add new vectors to the FAISS IVFFlat index
   - Rebuild index if > 10% of documents have been updated
   - Persist updated index to S3

4. Store CHUNK METADATA in DynamoDB:
   - chunk_id, document_id, chunk_text, chunk_position, token_count
   - embedding_model, embedding_version, indexed_at
   - document_metadata: title, domain, type, audience, author

5. Build INVERTED INDEX for keyword search:
   - Term → [document_id, chunk_id, position, TF-IDF score]
   - Store in OpenSearch for BM25 retrieval

6. Update KNOWLEDGE GRAPH:
   - Add new nodes (document) and edges (relationships found in enrichment)
   - Update neighbour lists for related documents

7. Publish INDEX UPDATE notification via SNS:
   - Notify search service that new content is available
   - Include document_id, version, domain, and type for routing

Indexing strategy:
- Real-time: individual document updates → immediate index refresh
- Batch: nightly full re-index of stale content (last 7 days)
- Incremental: delta index for new chunks only
"""


def build_rag_indexing_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.0, max_tokens=2048),
        system_prompt=RAG_INDEXING_PROMPT,
        tools=[generate_embeddings, index_to_opensearch, update_faiss_index,
               store_chunk_metadata, build_inverted_index, update_knowledge_graph,
               publish_index_update],
        name="rag_indexing_agent",
    )


def index_document(document: dict, chunks: list, enrichment: dict,
                    classification: dict) -> dict:
    agent = build_rag_indexing_agent()
    prompt = f"""
    Index this enriched knowledge document for RAG retrieval:

    Document Metadata:
    {json.dumps(document, indent=2)}

    Chunks: {len(chunks)} chunks ready for indexing

    Enrichment:
    {json.dumps(enrichment, indent=2)}

    Classification:
    {json.dumps(classification, indent=2)}

    Steps:
    1. Call generate_embeddings for each chunk and the full article summary
    2. Call index_to_opensearch with the document + all enrichment metadata
    3. Call update_faiss_index with the new embedding vectors
    4. Call store_chunk_metadata for all chunks in DynamoDB
    5. Call build_inverted_index for keyword search
    6. Call update_knowledge_graph with the relationship edges
    7. Call publish_index_update to notify the search service

    Return: indexed_chunks, opensearch_doc_id, faiss_vectors_added,
            knowledge_graph_nodes, index_version
    """
    response = agent(prompt)
    logger.info("RAG indexing done for document")
    return {"agent": "rag_indexing", "response": str(response)}
