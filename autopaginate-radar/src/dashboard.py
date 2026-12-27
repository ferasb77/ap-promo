"""Streamlit human-in-the-loop review dashboard for AutoPaginate Radar."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.db import RadarDB
from src.worker import run_scan

load_dotenv()

st.set_page_config(
    page_title="AutoPaginate Radar",
    page_icon="📡",
    layout="wide",
)

STATUS_BADGE_COLORS = {
    "pending": "orange",
    "posted": "green",
    "skipped": "gray",
    "ignored": "red",
}


@st.cache_resource
def get_db(db_path: str) -> RadarDB:
    """Return a cached WAL-mode RadarDB instance."""
    return RadarDB(db_path)


def _render_lead_card(db: RadarDB, lead: dict[str, Any]) -> None:
    """Render a bordered review card for a single lead."""
    lead_id = lead["id"]
    score = int(lead.get("intent_score", 0))
    status = str(lead.get("status", "pending"))
    badge_color = STATUS_BADGE_COLORS.get(status, "blue")

    with st.container(border=True):
        header_col, meta_col = st.columns([4, 1])
        with header_col:
            st.markdown(f"### [{lead['title']}]({lead['url']})")
            st.caption(
                f"**{lead['source'].upper()}** · `{lead['community']}` · "
                f"Intent Score: **{score}/10** · Captured: `{lead['created_at'][:19].replace('T', ' ')} UTC`"
            )
        with meta_col:
            st.badge(status.upper(), color=badge_color)

        if lead.get("match_reason"):
            st.markdown(f"**Match reason:** {lead['match_reason']}")

        snippet = (lead.get("body") or "").strip()
        with st.expander("Original Post Snippet", expanded=False):
            if snippet:
                st.write(snippet[:1500] + ("..." if len(snippet) > 1500 else ""))
            else:
                st.caption("No body text available for this thread.")

        draft_key = f"draft_{lead_id}"
        edited_draft = st.text_area(
            "Draft Reply",
            value=lead.get("draft_reply") or "",
            key=draft_key,
            height=130,
            placeholder="Write or refine your helpful reply here...",
        )

        with st.expander("One-Click Copy Reply", expanded=False):
            st.code(edited_draft or "(Draft is empty)", language=None)

        btn_save, btn_post, btn_skip, btn_open = st.columns(4)
        with btn_save:
            if st.button("Save Edit", key=f"save_{lead_id}", use_container_width=True):
                db.update_draft(lead_id, edited_draft)
                st.session_state["flash_message"] = ("success", "Draft saved.")
                st.rerun()
        with btn_post:
            if st.button(
                "Mark Posted",
                key=f"post_{lead_id}",
                type="primary",
                use_container_width=True,
            ):
                db.update_draft(lead_id, edited_draft)
                db.update_status(lead_id, "posted")
                st.session_state["flash_message"] = ("success", "Lead marked as posted.")
                st.rerun()
        with btn_skip:
            if st.button("Skip", key=f"skip_{lead_id}", use_container_width=True):
                db.update_status(lead_id, "skipped")
                st.session_state["flash_message"] = ("info", "Lead skipped.")
                st.rerun()
        with btn_open:
            st.link_button("Open Thread ↗", lead["url"], use_container_width=True)


def _render_community_breakdown(db: RadarDB) -> None:
    """Render a Pandas summary grouped by source and community."""
    all_leads = db.list_leads(status="all", min_score=0)
    if not all_leads:
        st.info("No leads stored yet. Run a scan to populate community statistics.")
        return

    df = pd.DataFrame(all_leads)
    df["is_posted"] = (df["status"] == "posted").astype(int)

    summary = (
        df.groupby(["source", "community"], as_index=False)
        .agg(
            total_leads=("id", "count"),
            avg_intent_score=("intent_score", "mean"),
            posted_count=("is_posted", "sum"),
        )
        .sort_values(by=["total_leads", "avg_intent_score"], ascending=[False, False])
    )
    summary["avg_intent_score"] = summary["avg_intent_score"].round(2)

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "source": "Source",
            "community": "Community",
            "total_leads": st.column_config.NumberColumn("Total Leads", format="%d"),
            "avg_intent_score": st.column_config.NumberColumn("Avg Intent Score", format="%.2f"),
            "posted_count": st.column_config.NumberColumn("Posted Count", format="%d"),
        },
    )


def main() -> None:
    """Render the AutoPaginate Radar Streamlit application."""
    db_path = os.getenv("DB_PATH", "data/radar.db")
    db = get_db(db_path)

    st.title("📡 AutoPaginate Radar")
    st.caption(
        "Human-in-the-loop Reddit & Hacker News outreach monitor powered by Anthropic Claude."
    )

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        st.error(
            "ANTHROPIC_API_KEY is not set. Add your Anthropic API key to `.env` (or container environment) "
            "before running scans. You can still review existing leads below."
        )

    if "flash_message" in st.session_state:
        level, msg = st.session_state.pop("flash_message")
        if level == "success":
            st.success(msg)
        elif level == "error":
            st.error(msg)
        else:
            st.info(msg)

    with st.sidebar:
        st.header("Filters & Controls")
        status_filter = st.selectbox(
            "Status",
            options=["pending", "posted", "skipped", "ignored", "all"],
            index=0,
        )
        min_score = st.slider(
            "Minimum Intent Score",
            min_value=0,
            max_value=10,
            value=7,
            step=1,
        )
        st.divider()
        if st.button("Run Scan Now", type="primary", use_container_width=True):
            if not api_key:
                st.error("Cannot run scan: ANTHROPIC_API_KEY is missing.")
            else:
                with st.spinner("Scanning Reddit RSS & Hacker News and evaluating with Claude..."):
                    try:
                        stats = asyncio.run(run_scan(db=db))
                        st.session_state["flash_message"] = (
                            "success",
                            (
                                f"Scan complete: fetched {stats['fetched']}, "
                                f"skipped {stats['skipped_seen']} seen, "
                                f"evaluated {stats['evaluated']}, "
                                f"queued {stats['queued']} high-intent leads."
                            ),
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.session_state["flash_message"] = (
                            "error",
                            f"Scan failed: {exc}",
                        )
                st.rerun()

    metrics = db.get_metrics()
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Discovered", metrics["total"])
    kpi2.metric("Pending Review", metrics["pending"])
    kpi3.metric("Posted", metrics["posted"])
    kpi4.metric("Skipped", metrics["skipped"])

    tab_queue, tab_communities = st.tabs(["Review Queue", "Community Breakdown"])

    with tab_queue:
        leads = db.list_leads(status=status_filter, min_score=min_score)
        if not leads:
            st.info(
                f"No leads match status='{status_filter}' with intent score >= {min_score}. "
                "Adjust filters or click **Run Scan Now** in the sidebar."
            )
        else:
            st.caption(f"Showing {len(leads)} lead(s).")
            for lead in leads:
                _render_lead_card(db, lead)

    with tab_communities:
        _render_community_breakdown(db)


if __name__ == "__main__":
    main()
