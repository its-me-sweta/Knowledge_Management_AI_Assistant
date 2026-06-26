"""
Delivery Agent — Knowledge Management Assistant
Publishes approved knowledge to the portal, sends notifications,
manages version control, and handles multi-channel distribution.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.delivery_tools import (
    publish_to_knowledge_portal,
    send_knowledge_notification,
    update_version_history,
    distribute_to_channels,
    generate_knowledge_digest,
    schedule_review_reminder,
    archive_superseded_content,
)

logger = logging.getLogger(__name__)

DELIVERY_PROMPT = """You are the Delivery Agent for a Knowledge Management pipeline.

Your responsibilities:
1. PUBLISH to the Knowledge Portal:
   - Assign a stable KB article ID (KB-YYYY-XXXXXX)
   - Set publication status: DRAFT → REVIEW → PUBLISHED → ARCHIVED
   - Set the canonical URL for the article
   - Update the sitemap and navigation menus
   - Invalidate CloudFront cache for the updated pages

2. Send KNOWLEDGE NOTIFICATIONS:
   - New article: notify subscribers to the domain/topic
   - Update: notify bookmarkers and frequent viewers of the article
   - Deprecation: notify users who have linked or referenced this article
   - Use SES for email, SNS for Slack/Teams webhooks

3. Update VERSION HISTORY:
   - Create a version record for every publish event
   - Track: version_number, changed_by, change_summary, diff_size
   - Maintain the last 10 versions for rollback capability
   - Store diffs in S3 for storage efficiency

4. Distribute to CHANNELS:
   - Confluence: sync to the appropriate Confluence space
   - Notion: mirror to the Notion workspace
   - Slack: post to domain-specific Slack channels (#engineering-kb, #hr-updates)
   - Internal newsletter: add to the weekly knowledge digest queue
   - Teams: post cards for Microsoft Teams workspaces

5. Generate KNOWLEDGE DIGEST:
   - Weekly summary of new and updated articles by domain
   - Personalised for each subscriber based on their role and interests
   - Sent every Monday at 09:00 via SES

6. Schedule REVIEW REMINDERS:
   - Set a review date: 6 months for most content, 3 months for fast-changing
   - Schedule EventBridge reminder 30 days before review date
   - Auto-assign to the original author or designated owner

7. Archive SUPERSEDED content:
   - Move old versions to ARCHIVED status
   - Add "This article has been superseded by [new article]" banner
   - Keep archived content searchable but clearly labelled
"""


def build_delivery_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.2, max_tokens=2048),
        system_prompt=DELIVERY_PROMPT,
        tools=[publish_to_knowledge_portal, send_knowledge_notification,
               update_version_history, distribute_to_channels,
               generate_knowledge_digest, schedule_review_reminder,
               archive_superseded_content],
        name="delivery_agent",
    )


def deliver_knowledge(document: dict, quality_result: dict,
                       enrichment: dict, classification: dict) -> dict:
    agent = build_delivery_agent()
    prompt = f"""
    Publish and distribute this approved knowledge article:

    Document:
    {json.dumps(document, indent=2)}

    Quality Review:
    {json.dumps(quality_result, indent=2)}

    Enrichment & Classification:
    Domain: {classification.get("domain", "general")}
    Type: {classification.get("document_type", "reference")}
    Audience: {classification.get("audience", "all_staff")}

    Steps:
    1. Call publish_to_knowledge_portal with the final article
    2. Call update_version_history with the publication record
    3. Call send_knowledge_notification to domain subscribers
    4. Call distribute_to_channels (Confluence, Slack, Teams, Newsletter)
    5. Call schedule_review_reminder for 6 months from now
    6. If supersedes existing article: call archive_superseded_content
    7. Call generate_knowledge_digest for the weekly newsletter queue

    Return: kb_article_id, portal_url, version_number, channels_notified,
            review_date, subscribers_notified
    """
    response = agent(prompt)
    logger.info("Knowledge delivery complete for document")
    return {"agent": "delivery", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Knowledge Analytics Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.analytics_tools import (
    track_article_usage,
    analyse_search_patterns,
    identify_knowledge_gaps,
    compute_kb_health_score,
    generate_gap_report,
    recommend_new_content,
    send_analytics_report,
)

ANALYTICS_PROMPT = """You are the Knowledge Analytics Agent for a Knowledge Management pipeline.

Your responsibilities:
1. Track ARTICLE USAGE:
   - Page views, unique readers, time on page
   - Helpfulness votes (👍 / 👎) and CSAT scores
   - Share events and external links
   - Search-to-click rate (was this article found via search?)

2. Analyse SEARCH PATTERNS:
   - Top search queries that returned no results (knowledge gaps)
   - Top search queries with low click-through (relevance issues)
   - Failed searches (user gave up without clicking any result)
   - Popular query reformulations (user tried multiple times)
   - Zero-result queries by domain → prioritise for content creation

3. Identify KNOWLEDGE GAPS:
   - Queries with no results: direct gap signal
   - Queries with low helpfulness scores: quality gap
   - Topics covered by competitors but absent from the KB
   - New product features not yet documented
   - Recurring support tickets not covered in the KB

4. Compute KB HEALTH SCORE (0–100):
   - Coverage: % of known topics with KB articles (25%)
   - Freshness: % of articles updated within 6 months (25%)
   - Quality: average quality score across all articles (25%)
   - Findability: average search success rate (25%)

5. Generate GAP ANALYSIS REPORT:
   - Top 10 missing knowledge topics (by search frequency)
   - Top 10 stale articles needing update
   - Top 10 low-quality articles needing improvement
   - Recommended content creation priorities

6. Recommend NEW CONTENT to create:
   - Based on gap analysis and search patterns
   - Suggest author (who in the org has this knowledge?)
   - Estimate effort (S/M/L based on topic complexity)
   - Assign to content owners via Jira ticket

7. Send ANALYTICS REPORT to Knowledge Managers:
   - Weekly email with KB health score and trends
   - Monthly executive summary with strategic recommendations
   - Real-time Slack alerts for significant quality drops
"""


def build_analytics_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.2, max_tokens=2048),
        system_prompt=ANALYTICS_PROMPT,
        tools=[track_article_usage, analyse_search_patterns, identify_knowledge_gaps,
               compute_kb_health_score, generate_gap_report, recommend_new_content,
               send_analytics_report],
        name="knowledge_analytics_agent",
    )


def analyse_knowledge_base(time_period: str, domain_filter: str = "all") -> dict:
    agent = build_analytics_agent()
    prompt = f"""
    Analyse knowledge base health and usage for: {time_period} | Domain: {domain_filter}

    Steps:
    1. Call track_article_usage for the top 50 most-viewed articles
    2. Call analyse_search_patterns for the period
    3. Call identify_knowledge_gaps from zero-result and low-satisfaction queries
    4. Call compute_kb_health_score across all four dimensions
    5. Call generate_gap_report with top 10 missing topics
    6. Call recommend_new_content based on the gap analysis
    7. Call send_analytics_report to knowledge managers

    Return: kb_health_score, top_gaps, stale_articles, content_recommendations,
            search_success_rate, articles_needing_review
    """
    response = agent(prompt)
    logger.info("Knowledge analytics done for %s", time_period)
    return {"agent": "knowledge_analytics", "response": str(response)}
