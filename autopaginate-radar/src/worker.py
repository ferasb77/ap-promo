"""Background polling worker for AutoPaginate Radar."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from dotenv import load_dotenv

from src.brain.evaluator import LeadEvaluator
from src.collectors.hackernews import fetch_hn_leads
from src.collectors.reddit import fetch_reddit_leads
from src.db import RadarDB

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path or os.getenv("CONFIG_PATH", DEFAULT_CONFIG_PATH))
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def get_env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a safe fallback."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; falling back to %d.", name, raw, default)
        return default


async def run_scan(
    db: RadarDB | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Execute one full collection + Anthropic evaluation + persistence cycle."""
    load_dotenv()
    cfg = config if config is not None else load_config()
    db_path = os.getenv("DB_PATH", "data/radar.db")
    owns_db = db is None
    store = db if db is not None else RadarDB(db_path)

    min_intent_score = get_env_int("MIN_INTENT_SCORE", 7)
    max_leads_per_scan = get_env_int("MAX_LEADS_PER_SCAN", 25)
    max_age_days = int(cfg.get("max_age_days", 7))
    exclude_keywords = cfg.get("exclude_keywords") or []

    reddit_cfg = cfg.get("reddit") or {}
    hn_cfg = cfg.get("hackernews") or {}
    product_cfg = cfg.get("product") or {}

    try:
        # Fail fast if ANTHROPIC_API_KEY is missing before hitting external APIs.
        evaluator = LeadEvaluator(product_config=product_cfg)

        reddit_task = fetch_reddit_leads(
            subreddits=reddit_cfg.get("subreddits") or [],
            keywords=reddit_cfg.get("keywords") or [],
            exclude_keywords=exclude_keywords,
            max_age_days=max_age_days,
            search_queries=reddit_cfg.get("search_queries") or [],
        )
        hn_task = fetch_hn_leads(
            queries=hn_cfg.get("queries") or [],
            max_age_days=max_age_days,
            exclude_keywords=exclude_keywords,
        )

        reddit_leads, hn_leads = await asyncio.gather(reddit_task, hn_task)
        combined = reddit_leads + hn_leads
        fetched_count = len(combined)

        # Deduplicate in-memory first, then against SQLite.
        unique_candidates: list[dict[str, Any]] = []
        seen_batch: set[str] = set()
        skipped_seen = 0

        for lead in combined:
            lead_id = lead["id"]
            if lead_id in seen_batch:
                skipped_seen += 1
                continue
            seen_batch.add(lead_id)

            if store.exists(lead_id):
                skipped_seen += 1
                continue
            unique_candidates.append(lead)

        to_evaluate = unique_candidates[:max_leads_per_scan]
        evaluated_count = 0
        queued_count = 0
        ignored_count = 0
        error_count = 0

        for lead in to_evaluate:
            try:
                result = await asyncio.to_thread(evaluator.evaluate, lead)
            except Exception as exc:  # noqa: BLE001
                error_count += 1
                logger.error("Anthropic evaluation failed for %s: %s", lead["id"], exc)
                continue

            status = "pending" if result.intent_score >= min_intent_score else "ignored"
            record = {
                **lead,
                "intent_score": result.intent_score,
                "match_reason": result.match_reason,
                "draft_reply": result.draft_reply,
                "status": status,
            }
            store.save_lead(record)
            evaluated_count += 1
            if status == "pending":
                queued_count += 1
            else:
                ignored_count += 1

        logger.info(
            "Scan complete | fetched=%d | skipped_as_seen=%d | evaluated=%d (cap=%d) | "
            "queued_high_intent=%d | ignored=%d | errors=%d",
            fetched_count,
            skipped_seen,
            evaluated_count,
            max_leads_per_scan,
            queued_count,
            ignored_count,
            error_count,
        )
        return {
            "fetched": fetched_count,
            "skipped_seen": skipped_seen,
            "evaluated": evaluated_count,
            "queued": queued_count,
            "ignored": ignored_count,
            "errors": error_count,
        }
    finally:
        if owns_db:
            store.close()


async def main() -> None:
    """Start the APScheduler polling loop and run an initial scan on startup."""
    poll_minutes = get_env_int("POLL_INTERVAL_MINUTES", 180)
    logger.info("Starting AutoPaginate Radar worker (poll interval: %d minutes).", poll_minutes)

    scheduler = AsyncIOScheduler(timezone=UTC)
    scheduler.add_job(
        run_scan,
        trigger="interval",
        minutes=poll_minutes,
        id="radar_poll",
        max_instances=1,
        coalesce=True,
        next_run_time=datetime.now(UTC),
    )
    scheduler.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await stop_event.wait()
    finally:
        scheduler.shutdown(wait=False)
        logger.info("AutoPaginate Radar worker stopped.")


if __name__ == "__main__":
    asyncio.run(main())
