"""Async Reddit RSS feed collector (no Reddit API keys required)."""

from __future__ import annotations

import asyncio
import calendar
import html
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import feedparser
import httpx

logger = logging.getLogger(__name__)

USER_AGENT = "AutoPaginateRadar/1.0 (+https://ap.enablemygrowth.com; public RSS reader)"
SUBREDDIT_DELAY_SECONDS = 1.5
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_html(raw_text: str) -> str:
    """Remove HTML tags, unescape entities, and normalize whitespace."""
    if not raw_text:
        return ""
    text = _HTML_TAG_RE.sub(" ", raw_text)
    text = html.unescape(text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _parse_entry_datetime(entry: Any) -> datetime | None:
    """Extract a timezone-aware UTC datetime from a feedparser entry."""
    time_struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if not time_struct:
        return None
    timestamp = calendar.timegm(time_struct)
    return datetime.fromtimestamp(timestamp, tz=UTC)


def _extract_entry_body(entry: Any) -> str:
    """Extract and clean text content from a Reddit RSS entry."""
    if entry.get("content") and isinstance(entry["content"], list):
        raw = entry["content"][0].get("value", "")
    else:
        raw = entry.get("summary", "") or entry.get("description", "")
    return _strip_html(raw)


async def fetch_reddit_leads(
    subreddits: list[str],
    keywords: list[str],
    exclude_keywords: list[str],
    max_age_days: int = 7,
) -> list[dict[str, Any]]:
    """Fetch recent Reddit posts via public RSS feeds and filter by keywords and age."""
    cutoff = datetime.now(UTC) - timedelta(days=max_age_days)
    pos_keywords = [kw.lower().strip() for kw in keywords if kw.strip()]
    neg_keywords = [kw.lower().strip() for kw in exclude_keywords if kw.strip()]

    leads: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml",
    }

    async with httpx.AsyncClient(headers=headers, timeout=20.0, follow_redirects=True) as client:
        for idx, sub in enumerate(subreddits):
            if idx > 0:
                await asyncio.sleep(SUBREDDIT_DELAY_SECONDS)

            url = f"https://www.reddit.com/r/{sub}/new/.rss"
            try:
                response = await client.get(url)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("Reddit RSS fetch failed for r/%s: %s", sub, exc)
                continue
            except Exception as exc:  # noqa: BLE001
                logger.warning("Unexpected error fetching r/%s: %s", sub, exc)
                continue

            try:
                feed = feedparser.parse(response.text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to parse RSS feed for r/%s: %s", sub, exc)
                continue

            for entry in feed.entries:
                entry_dt = _parse_entry_datetime(entry)
                if entry_dt is not None and entry_dt < cutoff:
                    continue

                title = _strip_html(entry.get("title", ""))
                body = _extract_entry_body(entry)
                link = entry.get("link", "").strip()
                raw_id = entry.get("id") or link
                if not raw_id or not link:
                    continue

                lead_id = f"reddit:{raw_id}"
                if lead_id in seen_ids:
                    continue

                searchable = f"{title}\n{body}".lower()
                if pos_keywords and not any(kw in searchable for kw in pos_keywords):
                    continue
                if neg_keywords and any(kw in searchable for kw in neg_keywords):
                    continue

                seen_ids.add(lead_id)
                created_at = (entry_dt or datetime.now(UTC)).isoformat()
                leads.append(
                    {
                        "id": lead_id,
                        "source": "reddit",
                        "community": f"r/{sub}",
                        "title": title or "(Untitled Reddit post)",
                        "url": link,
                        "body": body[:4000],
                        "created_at": created_at,
                    }
                )

    logger.info("Reddit collector matched %d leads across %d subreddits.", len(leads), len(subreddits))
    return leads
