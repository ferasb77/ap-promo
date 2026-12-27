"""Async Reddit RSS feed and search collector (no Reddit API keys required)."""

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

USER_AGENT = "python:autopaginate-radar:v1.0 (public RSS reader)"
REQUEST_DELAY_SECONDS = 1.5
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_SUBREDDIT_FROM_URL_RE = re.compile(r"reddit\.com/r/([^/]+)/", re.IGNORECASE)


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


def _extract_community(entry: Any, fallback: str) -> str:
    """Extract r/<subreddit> from a Reddit entry URL or tags, falling back if absent."""
    link = entry.get("link", "")
    match = _SUBREDDIT_FROM_URL_RE.search(link)
    if match:
        return f"r/{match.group(1)}"
    tags = entry.get("tags") or []
    if tags and isinstance(tags, list):
        term = str(tags[0].get("term", "")).strip()
        if term:
            return term if term.startswith("r/") else f"r/{term}"
    return fallback


def _search_time_window(max_age_days: int) -> str:
    """Map max_age_days to Reddit's search.rss `t` parameter."""
    if max_age_days <= 1:
        return "day"
    if max_age_days <= 7:
        return "week"
    if max_age_days <= 31:
        return "month"
    return "year"


def _process_entries(
    entries: list[Any],
    *,
    cutoff: datetime,
    pos_keywords: list[str],
    neg_keywords: list[str],
    seen_ids: set[str],
    fallback_community: str,
    require_keyword_match: bool,
) -> list[dict[str, Any]]:
    """Filter and normalize feedparser entries into lead records."""
    matched: list[dict[str, Any]] = []
    for entry in entries:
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
        if require_keyword_match and pos_keywords and not any(kw in searchable for kw in pos_keywords):
            continue
        if neg_keywords and any(kw in searchable for kw in neg_keywords):
            continue

        seen_ids.add(lead_id)
        created_at = (entry_dt or datetime.now(UTC)).isoformat()
        matched.append(
            {
                "id": lead_id,
                "source": "reddit",
                "community": _extract_community(entry, fallback_community),
                "title": title or "(Untitled Reddit post)",
                "url": link,
                "body": body[:4000],
                "created_at": created_at,
            }
        )
    return matched


async def fetch_reddit_leads(
    subreddits: list[str],
    keywords: list[str],
    exclude_keywords: list[str],
    max_age_days: int = 7,
    search_queries: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent Reddit posts via subreddit RSS feeds and public search RSS."""
    cutoff = datetime.now(UTC) - timedelta(days=max_age_days)
    pos_keywords = [kw.lower().strip() for kw in keywords if kw.strip()]
    neg_keywords = [kw.lower().strip() for kw in exclude_keywords if kw.strip()]
    queries = [q.strip() for q in (search_queries or []) if q.strip()]
    time_window = _search_time_window(max_age_days)

    leads: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    request_count = 0

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml",
    }

    async with httpx.AsyncClient(headers=headers, timeout=20.0, follow_redirects=True) as client:
        # 1. Poll each configured subreddit's /new/.rss feed.
        for sub in subreddits:
            if request_count > 0:
                await asyncio.sleep(REQUEST_DELAY_SECONDS)
            request_count += 1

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

            leads.extend(
                _process_entries(
                    feed.entries,
                    cutoff=cutoff,
                    pos_keywords=pos_keywords,
                    neg_keywords=neg_keywords,
                    seen_ids=seen_ids,
                    fallback_community=f"r/{sub}",
                    require_keyword_match=True,
                )
            )

        # 2. Poll Reddit's public search.rss across all subreddits for targeted queries.
        for query in queries:
            if request_count > 0:
                await asyncio.sleep(REQUEST_DELAY_SECONDS)
            request_count += 1

            params = {
                "q": query,
                "sort": "new",
                "t": time_window,
            }
            try:
                response = await client.get("https://www.reddit.com/search.rss", params=params)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("Reddit search RSS fetch failed for query %r: %s", query, exc)
                continue
            except Exception as exc:  # noqa: BLE001
                logger.warning("Unexpected error fetching Reddit search query %r: %s", query, exc)
                continue

            try:
                feed = feedparser.parse(response.text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to parse Reddit search RSS for query %r: %s", query, exc)
                continue

            leads.extend(
                _process_entries(
                    feed.entries,
                    cutoff=cutoff,
                    pos_keywords=pos_keywords,
                    neg_keywords=neg_keywords,
                    seen_ids=seen_ids,
                    fallback_community="r/reddit_search",
                    require_keyword_match=False,
                )
            )

    logger.info(
        "Reddit collector matched %d leads across %d subreddits and %d search queries.",
        len(leads),
        len(subreddits),
        len(queries),
    )
    return leads
