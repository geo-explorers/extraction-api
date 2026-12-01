"""
Configuration settings for the claim-quote extraction pipeline.

Loads configuration from environment variables using Pydantic Settings.
All settings can be overridden via .env file or environment variables.

Usage:
    from src.config.settings import settings

    print(settings.database_url)
"""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Anthropic output_config.effort levels; "" sends none (the model's default).
EFFORT_LEVELS = ("", "low", "medium", "high", "xhigh", "max")
# What debates.pick_moments does with a reel under min_reel_ms (moments_pick_short_reel, GEO-3716).
SHORT_REEL_CHOICES = ("flag", "refuse")


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    # Database
    database_url: str = Field(
        default="postgresql://user:password@localhost:5432/podcast_db",
        description="PostgreSQL connection string",
    )

    # Embeddings (optional; used by the premium pipeline when enabled)
    enable_embeddings: bool = Field(
        default=True,
        description="Enable embedding generation and storage (disable for deployment without embedding service)"
    )
    ollama_embedding_url: str = Field(
        default="http://localhost:11435",
        description="Ollama API endpoint for embedding operations",
    )
    ollama_embedding_model: str = Field(
        default="nomic-embed-text", description="Embedding model (768 dimensions)"
    )

    # Caching (embedding service LRU cache)
    cache_max_size: int = Field(
        default=10000, description="Maximum number of entries in LRU caches"
    )
    cache_ttl_hours: int = Field(
        default=1, description="Cache entry time-to-live in hours"
    )

    # Logging
    log_level: str = Field(
        default="INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR)"
    )
    log_file: str = Field(default="logs/extraction.log", description="Log file path")

    # claims.judge_equivalence: one Gemini call judges which candidates are logically
    # equivalent to a claim. Candidates come from the caller (typically geo-lens).
    claims_equivalence_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for claims.judge_equivalence (one call per claim, all candidates)",
    )
    claims_equivalence_temperature: float = Field(default=0.0)
    claims_equivalence_thinking_level: str = Field(
        default="",
        description="Gemini 3+ thinking level for claims.judge_equivalence: minimal|low|medium|high. Empty disables.",
    )

    # claims.score_highlights: a decision model (src/decisions) answers a fixed rubric
    # about each extracted claim with probabilities. The provider is a deployment
    # choice; the model is that provider's model name and must change with it.
    claims_highlights_provider: str = Field(
        default="perplexity",
        description="Decision-model provider for claims.score_highlights (see src/decisions)",
    )
    claims_highlights_model: str = Field(
        # The versioned id: `pplx-decider-v1-27b` became an alias of it in
        # October 2026 and the scores moved with it, so the name says what runs.
        default="pplx-decider-v1.1-27b",
        description="Model name sent to the claims.score_highlights provider (one request per claim)",
    )

    # API keys for LLM providers
    anthropic_api_key: str | None = Field(
        default=None,
        description="Anthropic API key for Claude models"
    )
    gemini_api_key: str | None = Field(
        default=None,
        description="Google Gemini API key"
    )
    # The Gemini ladder (src/infrastructure/gemini_ladder.py): when a model's
    # per-day quota runs out on GEMINI_API_KEY, or the key stops working, calls
    # move to the same model on the fallback key. The model never changes.
    gemini_fallback_api_key: str | None = Field(
        default=None,
        description="Second Gemini API key, from another Google project, used when GEMINI_API_KEY is out (unset = no fallback)"
    )
    # Billing/quota alerts (src/infrastructure/gemini_alerts.py).
    infra_alerts_slack_webhook_url: str | None = Field(
        default=None,
        description="Slack incoming-webhook URL for #infra-alerts; Gemini billing/quota refusals post here (unset = no alerts)"
    )
    perplexity_api_key: str | None = Field(
        default=None,
        description="Perplexity API key (Decisions API, used by the perplexity decision model)"
    )

    # Hatchet worker.
    # The Hatchet client reads HATCHET_CLIENT_TOKEN / HATCHET_CLIENT_HOST_PORT /
    # HATCHET_CLIENT_TLS_STRATEGY directly from the environment (see .env.example).
    hatchet_worker_slots: int = Field(
        default=10,
        description="Max concurrent task runs per worker (the provider rate limit is the real throttle)"
    )
    # Global provider rate limits (calls/min), enforced by Hatchet across ALL
    # workers via static keys. Set below the true provider quota — Hatchet uses
    # fixed windows, so leave headroom vs Gemini's sliding-window quota.
    gemini_global_rate_per_min: int = Field(
        default=100,
        description="Global Gemini calls/min across all workers (Hatchet static key 'gemini_global')"
    )
    claude_global_rate_per_min: int = Field(
        default=100,
        description="Global Claude calls/min across all workers (Hatchet static key 'claude_global')"
    )
    # Counts RUNS, not requests: a decision-model run makes one request per claim
    # (a debate has ~15, the task accepts up to 100). What actually holds requests
    # under Perplexity's 10/second is the task's `concurrency` (runs at once) times
    # the core's per-worker in-flight bound; this only smooths how fast runs start.
    decisions_global_rate_per_min: int = Field(
        default=20,
        description="Global decision-model task runs/min across all workers (Hatchet static key 'decisions_global')"
    )
    # Spend circuit breaker: hard hourly ceiling on LLM calls per provider.
    # 0 disables it. Distinct from the rate limiter — this caps total volume/$.
    llm_max_calls_per_hour: int = Field(
        default=0,
        description="Per-provider hourly LLM call ceiling (0 = disabled). Backstop against runaway loops."
    )

    # Gemini Guest/Keyword/Host Extraction. gemini-3.8-flash since 2026-10-26:
    # Google withdrew the 2.5 models from accounts created after the cutoff
    # (generateContent returns 404 "no longer available to new users") and
    # names 3.8-flash as the replacement for 2.5-flash.
    gemini_extraction_model: str = Field(
        default="gemini-3.8-flash",
        description="Gemini model for guest/keyword extraction"
    )
    gemini_extraction_temperature: float = Field(
        default=0.0,
        description="Temperature for extraction tasks (0 = deterministic)"
    )

    # Premium claim extraction (podcast.extract_claims: topics, claims, takeaways).
    # gemini-3.8-flash since 2026-10-14: on 6 episodes through the full
    # pipeline it matched gemini-3.1-pro-preview on every quality metric
    # (1-3% context-dependent, ~5% weak, 90%+ clean vs 8% / 25% / 63% for
    # gemini-2.5-pro) at $0.03/episode for the claims call instead of $0.14;
    # the trade is recall (about half of the 2.5-pro facts). Measured at
    # temperature 0.0, which is why the default moved from 0.2; Google advises
    # 1.0 for Gemini 3 models and warns lower values can loop, so JSON
    # validation failures and empty responses are the thing to watch early.
    gemini_premium_model: str = Field(
        default="gemini-3.8-flash",
        description="Gemini model for premium (podcast) claim extraction: topics, claims and key takeaways"
    )
    gemini_premium_temperature: float = Field(
        default=0.0,
        description="Temperature for premium extraction (0 = deterministic)"
    )
    # Podcast claim gate (podcast.extract_claims, gate step): detector reads
    # claims alone, repair reads flagged claims with the transcript. Measured
    # 2026-10-13 with 2.5-flash/2.5-pro: 11.1% -> 3.7% context-dependent at
    # ~$0.14/episode. 2026-10-14 sweep on the same claims: 3.8-flash repair
    # 3.7% -> 2.5% at half the repair cost; 3.8-flash detector equal to
    # 2.5-flash when run at its default thinking level (see PodcastClaimGate).
    podcast_gate_enabled: bool = Field(
        default=True,
        description="Run the context-dependence gate after podcast claim extraction; false passes claims through unchanged"
    )
    gemini_gate_detect_model: str = Field(
        default="gemini-3.8-flash",
        description="Gemini model that flags context-dependent podcast claims (claims alone, batched)"
    )
    gemini_gate_repair_model: str = Field(
        default="gemini-3.8-flash",
        description="Gemini model that rewrites or withholds flagged podcast claims against the transcript"
    )
    gemini_gate_temperature: float = Field(
        default=0.0,
        description="Temperature for both podcast claim gate calls"
    )
    premium_extraction_max_parallel_episodes: int = Field(
        default=20,
        description="Maximum number of episodes processed in parallel for premium extraction"
    )
    premium_extraction_gemini_calls_per_episode: int = Field(
        default=3,
        description="Estimated Gemini calls per episode for premium extraction rate limiting"
    )
    premium_extraction_rate_limit_max_tokens: int = Field(
        default=100,
        description="Maximum Gemini calls allowed per rate limit window for premium extraction"
    )
    premium_extraction_rate_limit_window_seconds: float = Field(
        default=60.0,
        description="Rate limit window in seconds for premium extraction calls"
    )

    # News Claim Extraction (POST /extract/news/claims) — scoped to the news
    # endpoint only; deliberately separate from gemini_premium_model so the
    # podcast premium pipeline is unaffected. gemini-3.5-flash with a low
    # thinking level gives ~2-5x faster extraction at equal/better claim
    # quality vs gemini-2.5-pro (benchmarked 2026-05-27). Called directly via
    # the google-genai SDK (not langchain build_chain) because thinking_level
    # requires the consolidated SDK that langchain 3.x does not expose.
    gemini_news_claim_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for news claim extraction (/extract/news/claims)"
    )
    gemini_news_claim_temperature: float = Field(
        default=0.2,
        description="Temperature for news claim extraction"
    )
    gemini_news_claim_thinking_level: str = Field(
        default="low",
        description="Gemini 3+ thinking level for news claim extraction: minimal|low|medium|high. 'low' is adaptive (fast on light stories, thinks on dense ones) and holds claim coverage; 'minimal' degrades dense multi-source stories."
    )

    # News Debate Extraction — a separate definition-led pass. Keeping these
    # controls independent lets us spend more reasoning on the comparatively
    # small compose-and-review decision without slowing the large factual
    # extraction prompt. It defaults to the same proven Flash model.
    gemini_news_debate_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for source-grounded news debate generation"
    )
    gemini_news_debate_temperature: float = Field(
        default=0.0,
        description="Temperature for news debate generation (0 = stable candidate gating)"
    )
    gemini_news_debate_thinking_level: str = Field(
        default="medium",
        description="Gemini 3+ thinking level for source-grounded news debates: minimal|low|medium|high. Empty disables."
    )
    gemini_news_debate_review_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for reject-only semantic review of news debates"
    )
    gemini_news_debate_review_temperature: float = Field(
        default=0.0,
        description="Temperature for news debate semantic review"
    )
    gemini_news_debate_review_thinking_level: str = Field(
        default="high",
        description="Gemini 3+ thinking level for news debate semantic review. Empty disables."
    )
    # Collection review (news.review_collections). The defaults are the values
    # the module docstring's numbers were measured on; the task runs on the
    # WORKER service, whose env is separate from the API's.
    news_collection_review_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for the news collection review (group/rescue/check/order/merge review)"
    )
    news_collection_review_temperature: float = Field(
        default=0.1,
        description="Temperature for the news collection review"
    )
    news_debate_semantic_review_enforced: bool = Field(

        default=True,
        description="Reject candidates that fail semantic review. False runs the reviewer in shadow mode."
    )
    news_debate_zero_retry_enabled: bool = Field(
        default=True,
        description="When first-pass review accepts zero debate candidates but generation produced some, take one fresh generation + review draw. Thin-supply stories sit at the 2-floor with no margin, so a single review flip otherwise zeroes the collection."
    )
    news_debate_underfilled_rescue_enabled: bool = Field(
        default=True,
        description="Run one additional grounded candidate + semantic-review pass when one or two debates survive."
    )
    news_debate_second_opinion_enabled: bool = Field(
        default=True,
        description="When the first debate review leaves fewer than two cards, or none on the headline's disagreement, re-judge the cards it rejected on the two judgment gates alone in one smaller call (headline + story facts, no sources). Either reading passing a judgment gate passes it."
    )
    news_debate_off_headline_slots: int = Field(
        default=1,
        ge=0,
        description="How many published debate cards may sit off the headline's disagreement (the review's on_headline=false), beyond what the floor of two needs. Every on-headline card publishes first. 1 = a four-card block carries at most one neighbouring debate; 4 = publish whatever the review passed."
    )

    # News Claim Extraction — Claude fallback (POST /extract/news/claims/claude)
    # Runs the same factual + grounded-debate contracts as Gemini, just on
    # Anthropic Claude. news-worker calls this only when the Gemini path
    # errors out, so a Gemini outage no longer drops the pipeline onto a weaker
    # locally-defined prompt (root cause of the 2026-06-10 inverted-claim
    # incident). Requires anthropic_api_key (ANTHROPIC_API_KEY env).
    # claude-sonnet-4-6 since 2026-11-05: the Anthropic account the services moved to that day (Arturas's) has no
    # claude-sonnet-4-5, which answered 404 "model: claude-sonnet-4-5" (topic extraction failed after 3 attempts).
    news_claim_claude_model: str = Field(
        default="claude-sonnet-4-6",
        description="Anthropic Claude model for the news-claim Claude fallback endpoint (also topic extraction). Same strong prompt as the Gemini path."
    )
    news_claim_claude_max_tokens: int = Field(
        default=32000,
        description="Max output tokens for the Claude news-claim fallback (dense multi-source stories can produce many claims)."
    )

    # Debate moment reels (GEO-3638): transcript.punctuate and debates.pick_moments
    # write, rather than choose, so they run on Claude, not the decision model.
    # Same account and rate limit (claude_global) as the news Claude path.
    # moments_claude_* is transcript.punctuate's; debates.pick_moments (the pick, its judge
    # and the claim-link call) has its own moments_pick_claude_* since GEO-3702.
    moments_claude_model: str = Field(
        default="claude-sonnet-4-6",
        description="Anthropic Claude model for transcript.punctuate (GEO-3638)."
    )
    moments_claude_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for transcript.punctuate, sent only to a model that takes one (claude_json.takes_temperature)."
    )
    moments_claude_max_tokens: int = Field(
        default=16000,
        description="Max output tokens per transcript.punctuate call. It answers in indices, growing with the transcript (~7k compact at the 15,000-word cap)."
    )
    # claude-sonnet-5-5 at effort low since GEO-3702: on the 20-debate offline set (12 Nov) its
    # reels were preferred 10 vs 6 over claude-sonnet-4-6's, at $0.80-0.89 vs $1.46 for the 20 and
    # ~22 s a reel. To restore the earlier picker: MOMENTS_PICK_CLAUDE_MODEL=claude-sonnet-4-6,
    # MOMENTS_PICK_CLAUDE_EFFORT= (empty) and MOMENTS_PICK_CLAUDE_MAX_TOKENS=16000.
    moments_pick_claude_model: str = Field(
        default="claude-sonnet-5-5",
        description="Anthropic Claude model for debates.pick_moments: the pick, its judge and the claim-link call (GEO-3702)."
    )
    moments_pick_claude_effort: str = Field(
        default="low",
        description="output_config.effort for debates.pick_moments: low|medium|high|xhigh|max. Empty sends none (the model's default; what claude-sonnet-4-6 ran with)."
    )
    moments_pick_claude_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for debates.pick_moments, sent only to a model that takes one (claude_json.takes_temperature): claude-sonnet-5-5 rejects it."
    )
    moments_pick_claude_max_tokens: int = Field(
        default=32000,
        description="Max output tokens per debates.pick_moments call, thinking included: three reels under a JSON schema run about 2k, and the rest leaves room for the model's thinking (16000 under claude-sonnet-4-6, which did not think)."
    )

    # GEO-3716: what debates.pick_moments does when the reel it kept (judged, or taken under the
    # deadline) plays under the request's min_reel_ms, 50 s by default, under either link_claims. Such
    # a reel is sent back first (GEO-3741), so this is the reel left when every answer played short.
    # "refuse" (default since GEO-3741): fail the pick as final, so geo-chat has no story reel for the
    # debate: a backfill over a live story reel keeps it (GEO-3730), and a debate without one gets
    # the earlier, claim-built reel (it is never left without a reel). "flag": return it with
    # short_reel set and a warning logged; geo-chat does not read the flag, so it publishes the reel.
    moments_pick_short_reel: str = Field(
        default="refuse",
        description="What debates.pick_moments does with a reel still under min_reel_ms after its send-backs: refuse (fail as final; geo-chat keeps a live story reel, else uses its earlier reel) or flag (return it with short_reel set).",
    )

    @field_validator("moments_pick_short_reel")
    @classmethod
    def _known_short_reel(cls, value: str) -> str:
        # A typo would silently flag (or refuse) every short reel, so it fails at startup instead.
        choice = value.strip().lower()
        if choice not in SHORT_REEL_CHOICES:
            raise ValueError(f"moments_pick_short_reel must be one of {list(SHORT_REEL_CHOICES)}, not {value!r}")
        return choice

    @field_validator("moments_pick_claude_effort")
    @classmethod
    def _known_effort(cls, value: str) -> str:
        # A typo would be a 400 on every pick (the reel falling back to geo-chat's picker), so it
        # fails at startup instead.
        effort = value.strip().lower()
        if effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {list(EFFORT_LEVELS)} (empty sends none), not {value!r}")
        return effort

    # Generalized claim extraction (claims.extract DAG) — one pipeline for any
    # text media: debate transcripts, research papers, news articles, podcasts,
    # talks, generic documents. Deliberately separate from gemini_premium_model
    # and gemini_news_claim_model so each pipeline stays independently tunable.
    # Defaults to the pro tier rather than flash: this endpoint serves
    # unbenchmarked media (multi-hour debates, dense papers), so quality
    # headroom beats the flash speedup. gemini-3.1-pro-preview since
    # 2026-10-26: gemini-2.5-pro is withdrawn for accounts created after the
    # cutoff (404 "no longer available to new users") and Google names
    # 3.1-pro-preview as its replacement; no GA 3.x pro exists yet. Swap a GA
    # pro in via CLAIMS_EXTRACT_MODEL once released.
    # Cost/speed downshift: CLAIMS_EXTRACT_MODEL=gemini-3.8-flash (the
    # podcast pipeline's benchmarked choice, 2026-10-14).
    claims_extract_model: str = Field(
        default="gemini-3.1-pro-preview",
        description="Gemini model for the generalized claims.extract DAG"
    )
    claims_extract_temperature: float = Field(
        default=0.2,
        description="Temperature for generalized claim extraction"
    )
    # Empty by default because the default model is 2.5-era: thinking_level is
    # a Gemini 3+ control and attaching it to a 2.5 model errors. Set to
    # minimal|low|medium|high only alongside a Gemini 3+ CLAIMS_EXTRACT_MODEL.
    claims_extract_thinking_level: str = Field(
        default="",
        description="Gemini 3+ thinking level for claims.extract: minimal|low|medium|high. Empty disables (required with 2.5-era models)."
    )

    # Claim entity linking (claims.link_entities) — index-selection over a
    # caller-supplied vocabulary. A light classification task, so it defaults
    # to the flash tier with adaptive low thinking (same pairing proven for
    # news claim extraction, 2026-05-27); independently tunable per the
    # one-knob-per-pipeline convention.
    claims_link_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for claims.link_entities annotation"
    )
    claims_link_temperature: float = Field(
        default=0.1,
        description="Temperature for claim entity linking (index selection wants determinism)"
    )
    claims_link_thinking_level: str = Field(
        default="low",
        description="Gemini 3+ thinking level for claims.link_entities: minimal|low|medium|high. Empty disables (required if overriding to a 2.5-era model)."
    )
    claims_link_max_vocabulary: int = Field(
        default=2000,
        description="Max vocabulary items per facet in claims.link_entities (contract cap, applied at import)"
    )

    # Geo entity resolution (geo.resolve_entities) — read-only matching knobs.
    geo_resolve_match_threshold: float = Field(
        default=0.85,
        description="Similarity threshold for geo.resolve_entities name matching (news-worker parity)"
    )
    geo_resolve_max_candidates: int = Field(
        default=30,
        description="Candidates fetched per name query in geo.resolve_entities"
    )
    # Team-wide graph constants for the team_priority selection cascade —
    # properties of the shared Geo graph (agreed dedup rules), not caller
    # domain concepts. Overridable for other graph deployments.
    geo_featured_tag_id: str = Field(
        default="b69b8b1659df4e6d99d79956a30e8932",
        description="Featured-marker tag entity id (cascade tier)"
    )
    geo_curated_tag_id: str = Field(
        default="7f796eb5bfc5449c98649bf7d996a2ca",
        description="Curated-marker tag entity id (cascade tier)"
    )
    geo_score_property_id: str = Field(
        default="85a4668a42fa4f488969c0a9de0c294b",
        description="Score property id; >=2 scored candidates escalate to ambiguous"
    )
    geo_catchall_space_id: str = Field(
        default="b5a31f8182b042437ede0f84ee02f104",
        description="Catch-all space demoted by the properly-placed cascade tier"
    )
    geo_dataset_space_ids: str = Field(
        default="5908c73ad336472ccbd983491d2d17e4,941964642f4d3e70ef48f54a3915277d,44eb138f564fbed6ed9ce543de1b849c,da96a4c26e718bfa6c27c3b1f3c316cd,1b3d2963d14de99d4e440000125edb65",
        description="Comma-separated dataset space ids (excluded from canonical selection)"
    )

    @property
    def geo_dataset_space_ids_list(self) -> list[str]:
        return [s.strip() for s in self.geo_dataset_space_ids.split(",") if s.strip()]

    # API Configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="API server host"
    )
    port: int = Field(
        default=8000,
        description="API server port (Railway sets this via PORT env var)"
    )
    api_timeout: int = Field(
        default=0,
        description="Maximum request timeout in seconds (0 = no timeout)"
    )
    api_key: str = Field(
        default="change-me-in-production",
        description="API key for authentication (X-API-Key header). Still accepted alongside API_KEYS."
    )
    api_keys: str = Field(
        default="",
        description=(
            "Additional accepted API keys, comma-separated, each 'label:key' or read-only "
            "'label:ro:key' (e.g. 'news-worker:k1,agent-ops:ro:k2'). Remove an entry to revoke "
            "that caller alone; the label names the caller in logs. A read-only key may only "
            "make GET requests (inspect prompts, runs, inputs, step outputs, logs)."
        ),
    )

    # Podcast publishing (postgres_to_geo "Export API").
    # The podcast.export task forwards to this service's POST /api/export. In
    # prod this MUST be the *.railway.internal address: a synchronous publish
    # runs ~25 min, and only Railway's private network (no L7 edge proxy) lets a
    # connection idle that long without a 502. The public *.up.railway.app URL
    # would still time out.
    postgrestogeo_url: str = Field(
        default="http://localhost:3000",
        description="Base URL of the postgres_to_geo export service (prod: http://postgrestogeo.railway.internal:3000)"
    )
    postgrestogeo_api_key: str | None = Field(
        default=None,
        description="X-API-Key for the postgres_to_geo /api/export endpoint"
    )

    # Geo / Hypergraph knowledge graph (read side).
    # geo.fetch_entities and the geo.assign_spaces_to_sheet DAG read canonical
    # spaces and typed entities from the Geo GraphQL API. A headless worker cannot
    # use the HyperGraph MCP, so it queries this HTTP endpoint directly. Reads are
    # UNAUTHENTICATED (matching the geo-explorers reference clients).
    hypergraph_graphql_url: str = Field(
        default="https://api-testnet.geobrowser.io/graphql",
        description="Geo GraphQL endpoint for reading spaces/entities (mainnet: https://api.geobrowser.io/graphql)"
    )
    hypergraph_api_key: str | None = Field(
        default=None,
        description="Optional bearer key for the Geo GraphQL endpoint. Reads are normally unauthenticated; leave unset."
    )
    geo_root_space_id: str = Field(
        default="a19c345ab9866679b001d7d2138d88a1",
        description="Geo root space id (the 'Geo' space). Canonical spaces are its subspaces, fetched dynamically."
    )
    geo_canonical_space_ids: str | None = Field(
        default=None,
        description="Optional override: comma-separated space ids to assign against. Unset = subspaces of geo_root_space_id (dynamic)."
    )

    # Google Sheets export (service-account auth).
    # sheets.export_table and geo.assign_spaces_to_sheet create a NEW spreadsheet
    # via gspread. A headless worker authenticates with a service-account key:
    # provide it inline as JSON (preferred for Railway env vars) or as a file path.
    # The created sheet lives in the service account's own Drive, so it is shared
    # with google_sheets_share_email (and/or created inside google_drive_folder_id)
    # to be visible to a human.
    google_service_account_json: str | None = Field(
        default=None,
        description="Service-account key as inline JSON (preferred). Takes precedence over the file path."
    )
    google_service_account_file: str | None = Field(
        default=None,
        description="Path to a service-account JSON key file (fallback when google_service_account_json is unset)."
    )
    google_sheets_share_email: str | None = Field(
        default=None,
        description="Email the created spreadsheet is shared with (writer role), so it is visible outside the service account."
    )
    google_drive_folder_id: str | None = Field(
        default=None,
        description="Optional Drive/Shared-Drive folder ID to create the spreadsheet in."
    )

    # Geo entity->space assignment (Gemini, schema-enforced JSON).
    # The assign_spaces step classifies each fetched entity against the fetched
    # canonical spaces. Kept separate from the other Gemini model settings so this
    # pipeline can be tuned independently.
    gemini_space_assignment_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model for assigning canonical spaces to entities"
    )
    gemini_space_assignment_temperature: float = Field(
        default=0.0,
        description="Temperature for space assignment (0 = deterministic)"
    )
    space_assignment_batch_size: int = Field(
        default=50,
        description="Entities per Gemini call in the space-assignment step. Kept modest because each item now emits a reasoning field (larger output → truncation risk at big batches)."
    )
    space_assignment_concurrency: int = Field(
        default=8,
        ge=1,
        description="Max concurrent Gemini calls in the space-assignment step (batches run in a bounded thread pool)."
    )


# Global settings instance
settings = Settings()
