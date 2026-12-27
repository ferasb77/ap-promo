"""Async Hacker News collector using the public Algolia Search API."""

from __future__ import annotations

import html
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

logger = logging.getLogger(__name__)

ALGOLIA_SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"
USER_AGENT = "AutoPaginateRadar/1.0 (+https://ap.enablemygrowth.com)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_html(raw_text: str) -> str:
    """Remove HTML tags, unescape entities, and normalize whitespace."""
    if not raw_text:
        return ""
    text = _HTML_TAG_RE.sub(" ", raw_text)
    text = html.unescape(text)
    return _WHITESPACE_RE.sub(" ", text).strip()


async def fetch_hn_leads(
    queries: list[str],
    max_age_days: int = 7,
    exclude_keywords: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent Hacker News stories and comments matching queries via Algolia."""
    cutoff_dt = datetime.now(UTC) - timedelta(days=max_age_days)
    cutoff_ts = int(cutoff_dt.timestamp())
    neg_keywords = [kw.lower().strip() for kw in (exclude_keywords or []) if kw.strip()]

    deduped: dict[str, dict[str, Any]] = {}

    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(headers=headers, timeout=20.0) as client:
        for query in queries:
            params = {
                "query": query,
                "tags": "(story,comment)",
                "numericFilters": f"created_at_i>{cutoff_ts}",
                "hitsPerPage": 15,
            }
            try:
                response = await client.get(ALGOLIA_SEARCH_URL, params=params)
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("HN Algolia fetch failed for query %r: %s", query, exc)
                continue
            except Exception as exc:  # noqa: BLE001
                logger.warning("Unexpected error fetching HN query %r: %s", query, exc)
                continue

            for hit in payload.get("hits", []):
                object_id = str(hit.get("objectID", "")).strip()
                if not object_id:
                    continue

                lead_id = f"hn:{object_id}"
                if lead_id in deduped:
                    continue

                tags = hit.get("_tags") or []
                is_comment = "comment" in tags
                community = "HN Comment" if is_comment else "HN Story"

                raw_title = hit.get("title") or hit.get("story_title") or ""
                title = _strip_html(raw_title) or f"Hacker News item #{object_id}"

                raw_body = (
                    hit.get("comment_text")
                    or hit.get("story_text")
                    or hit.get("url")
                    or ""
                )
                body = _strip_html(raw_body)

                searchable = f"{title}\n{body}".lower()
                if neg_keywords and any(kw in searchable for kw in neg_keywords):
                    continue

                created_i = hit.get("created_at_i")
                if isinstance(created_i, (int, float)):
                    created_at = datetime.fromtimestamp(created_i, tz=UTC).isoformat()
                else:
                    created_at = str(hit.get("created_at") or datetime.now(UTC).isoformat())

                deduped[lead_id] = {
                    "id": lead_id,
                    "source": "hackernews",
                    "community": community,
                    "title": title,
                    "url": f"https://news.ycombinator.com/item?id={object_id}",
                    "body": body[:4000],
                    "created_at": created_at,
                }

    leads = list(deduped.values())
    logger.info("Hacker News collector matched %d unique leads across %d queries.", len(leads), len(queries))
    return leads
