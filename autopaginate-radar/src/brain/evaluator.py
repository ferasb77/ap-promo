"""Gemini API lead evaluator using structured JSON output."""

from __future__ import annotations

import logging
import os
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-2.5-flash"


class EvaluationResult(BaseModel):
    """Structured evaluation output returned by Gemini."""

    intent_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Buying/adoption intent score from 1 (unrelated) to 10 (explicit tool request).",
    )
    match_reason: str = Field(
        ...,
        description="Concise 1-2 sentence explanation of why this score was assigned.",
    )
    draft_reply: str = Field(
        ...,
        description=(
            "Helpful, non-salesy reply under 90 words if intent_score >= 7, "
            "or an empty string if intent_score < 7."
        ),
    )


class LeadEvaluator:
    """Scores candidate leads and drafts helpful outreach replies via Gemini."""

    def __init__(self, product_config: dict[str, Any], api_key: str | None = None) -> None:
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your .env file or environment "
                "before running AutoPaginate Radar evaluations."
            )

        self.product_config = product_config
        self.client = genai.Client(api_key=resolved_key)
        self._system_instruction = self._build_system_instruction(product_config)

    @staticmethod
    def _build_system_instruction(product_config: dict[str, Any]) -> str:
        name = product_config.get("name", "AutoPaginate")
        url = product_config.get("url", "https://ap.enablemygrowth.com")
        store_url = product_config.get("store_url", "")
        features = product_config.get("features") or []
        features_block = "\n".join(f"- {feat}" for feat in features)

        return f"""You are an outreach analyst evaluating Reddit and Hacker News threads for {name}.

Product details:
- Name: {name}
- Website: {url}
- Chrome Web Store: {store_url}
- Key features:
{features_block}

Scoring rubric (1-10):
- 8-10: Explicit request for a Chrome extension, web clipper, full-page screenshot tool, multi-page web-to-PDF exporter, or webpage archiving tool.
- 6-7: Expresses pain with browser Print-to-PDF, broken layouts, infinite scroll capture, saving multi-page articles/docs, or redacting sensitive/PII info before archiving/exporting.
- 1-5: Unrelated topic, general news, self-promotion, textbook/piracy requests, hiring/jobs, or mentions PDFs in an unrelated context (e.g., editing local PDFs or resumes).

Reply drafting rules:
- If intent_score >= 7:
  - Write a genuinely helpful, human, non-salesy reply strictly UNDER 90 words.
  - Address the user's specific problem or workflow first (practical tip or empathy).
  - Naturally mention {name} with only 1-2 features directly relevant to their pain point.
  - Include {url} at most once (do not include both URLs, do not use marketing buzzwords or exclamation spam).
- If intent_score < 7:
  - Set draft_reply to an empty string "".
"""

    def evaluate(self, lead: dict[str, Any]) -> EvaluationResult:
        """Evaluate a single lead synchronously and return an EvaluationResult."""
        user_prompt = (
            f"Source: {lead.get('source', 'unknown')}\n"
            f"Community: {lead.get('community', 'unknown')}\n"
            f"Title: {lead.get('title', '')}\n"
            f"URL: {lead.get('url', '')}\n"
            f"Body:\n{lead.get('body', '')[:3000]}"
        )

        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=self._system_instruction,
                response_mime_type="application/json",
                response_schema=EvaluationResult,
                temperature=0.3,
            ),
        )

        if getattr(response, "parsed", None) is not None and isinstance(response.parsed, EvaluationResult):
            result = response.parsed
        else:
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise ValueError("Gemini returned an empty response for lead evaluation.")
            result = EvaluationResult.model_validate_json(raw_text)

        if result.intent_score < 7 and result.draft_reply:
            result = EvaluationResult(
                intent_score=result.intent_score,
                match_reason=result.match_reason,
                draft_reply="",
            )

        return result
