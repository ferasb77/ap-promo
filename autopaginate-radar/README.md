# AutoPaginate Radar

Containerized, human-in-the-loop outreach monitoring system for [AutoPaginate](https://ap.enablemygrowth.com).

It polls public Reddit RSS feeds (no Reddit API keys required) and the Hacker News Algolia Search API for high-intent threads about web-to-PDF capture, multi-page archiving, web clipping, and full-page screenshots, scores each lead (1–10) with Anthropic Claude (`claude-haiku-5-5` by default) structured JSON output, drafts a concise non-salesy reply for leads scoring `>= 7`, persists everything in WAL-mode SQLite, and serves a Streamlit review dashboard.

## Architecture

- **`worker`** (`python -m src.worker`): Runs an `APScheduler` (`AsyncIOScheduler`) job on startup and every `POLL_INTERVAL_MINUTES`, deduplicating against SQLite and capping Anthropic evaluations at `MAX_LEADS_PER_SCAN`.
- **`dashboard`** (`streamlit run src/dashboard.py`): Exposes port `8501` for reviewing, editing, one-click copying, and updating lead statuses (`pending`, `posted`, `skipped`, `ignored`), plus an on-demand **Run Scan Now** trigger and community breakdown analytics.
- **SQLite (WAL mode)**: Shared via `./data:/app/data` so `worker` and `dashboard` read and write concurrently without lock errors.

## Quick Start (Docker Compose)

1. Navigate to the project directory and create your `.env` file:

   ```bash
   cd autopaginate-radar
   cp .env.example .env
   ```

2. Edit `.env` and set your Anthropic API key:

   ```env
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   ANTHROPIC_MODEL=claude-haiku-5-5
   POLL_INTERVAL_MINUTES=180
   MIN_INTENT_SCORE=7
   MAX_LEADS_PER_SCAN=25
   DB_PATH=data/radar.db
   ```

3. Build and start both services:

   ```bash
   docker compose up -d --build
   ```

4. Open the review dashboard at `http://localhost:8501`.

5. View worker logs or stop services:

   ```bash
   docker compose logs -f worker
   docker compose down
   ```

## Configuration

Customize product metadata, subreddits, positive/negative keywords, `max_age_days`, and Hacker News queries in `config.yaml` (mounted read-only into both containers).
