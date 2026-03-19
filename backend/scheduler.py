"""
Scheduler for Thine — APScheduler Proactive Push Engine.

Why BackgroundScheduler + asyncio.run() (not AsyncIOScheduler):
AsyncIOScheduler attempts to manage its own event loop, which conflicts
with FastAPI's uvicorn-managed loop. BackgroundScheduler runs jobs in
background threads. We wrap async calls with asyncio.run() inside
synchronous job functions — this creates a fresh loop per job execution,
avoiding all conflicts.

Default timezone is IST — Thine is built for Indian founders.
"""

import json
import asyncio
import logging
from pathlib import Path
from datetime import datetime, date
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler

logger = logging.getLogger("thine.scheduler")

# ══════════════════════════════════
#  CONFIG PERSISTENCE
# ══════════════════════════════════

MEMORY_DIR = Path(__file__).parent / "memory_store"
MEMORY_DIR.mkdir(exist_ok=True)
CONFIG_FILE = MEMORY_DIR / "config.json"
STORY_CACHE_FILE = MEMORY_DIR / "story_cache.json"
CHATS_DIR = Path(__file__).parent / "chats"
CHATS_DIR.mkdir(exist_ok=True)


def save_config(api_key: str, user_timezone: str = "Asia/Kolkata"):
    """
    Persist API key and timezone for scheduled jobs.
    NOTE: In a multi-user deployment, encrypt with Fernet and a server secret.
    """
    CONFIG_FILE.write_text(json.dumps({
        "api_key": api_key,
        "timezone": user_timezone,
        "saved_at": datetime.now().isoformat(),
    }, indent=2))


def load_config() -> Optional[dict]:
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text())
    return None


# ══════════════════════════════════
#  PROACTIVE MESSAGE INJECTION
# ══════════════════════════════════

def inject_proactive_message(pattern: dict):
    """
    Write proactive message to today's chat JSON, prepended to messages
    array so it appears first when the founder opens the app.

    Checks for existing proactive message — do not inject twice same day.
    """
    today_str = date.today().isoformat()
    chat_path = CHATS_DIR / f"chat_{today_str}.json"

    if chat_path.exists():
        chat = json.loads(chat_path.read_text())
    else:
        chat = {"date": today_str, "messages": [], "context_summary": None}

    # Check if a proactive message already exists today
    for msg in chat["messages"]:
        if msg.get("proactive"):
            logger.info("Proactive message already exists today — skipping.")
            return

    # Build proactive message object
    proactive_msg = {
        "role": "thine",
        "content": pattern["message"],
        "timestamp": datetime.now().isoformat(),
        "proactive": True,
        "emotion": pattern.get("dominant_emotion", "neutral"),
        "emotion_color": pattern.get("emotion_color", "#888880"),
        "topics": pattern.get("top_topics", []),
    }

    # Prepend — so it's the first thing the founder sees
    chat["messages"].insert(0, proactive_msg)
    chat_path.write_text(json.dumps(chat, indent=2))
    logger.info(f"✓ Proactive message injected for {today_str}")


# ══════════════════════════════════
#  SCHEDULED JOBS (sync wrappers)
# ══════════════════════════════════

def daily_pattern_push():
    """
    Daily job (7 AM): generate weekly pattern and inject proactive message.
    Sync function — calls asyncio.run() for async pipeline.
    """
    config = load_config()
    if not config or not config.get("api_key"):
        logger.warning("No API key configured — skipping daily pattern push.")
        return

    api_key = config["api_key"]
    logger.info("Running daily pattern push...")

    try:
        from emotion_service import generate_weekly_pattern
        pattern = asyncio.run(generate_weekly_pattern(api_key))

        if pattern and pattern.get("message"):
            inject_proactive_message(pattern)
            logger.info(f"Daily push complete: {pattern['dominant_emotion']}")
        else:
            logger.info("Not enough data for proactive message yet.")

    except Exception as e:
        logger.error(f"Daily pattern push failed: {e}")


def weekly_story_cache():
    """
    Weekly job (Sunday 2 AM): rebuild the Story timeline cache.
    Sync function — calls asyncio.run() for async pipeline.
    """
    config = load_config()
    if not config or not config.get("api_key"):
        logger.warning("No API key configured — skipping story cache rebuild.")
        return

    api_key = config["api_key"]
    logger.info("Rebuilding story cache...")

    try:
        from emotion_service import build_full_story
        story = asyncio.run(build_full_story(api_key))

        cache = {
            "weeks": story,
            "generated_at": datetime.now().isoformat(),
            "weeks_built": len(story),
        }
        STORY_CACHE_FILE.write_text(json.dumps(cache, indent=2))
        logger.info(f"Story cache rebuilt: {len(story)} weeks")

    except Exception as e:
        logger.error(f"Story cache rebuild failed: {e}")


# ══════════════════════════════════
#  SCHEDULER LIFECYCLE
# ══════════════════════════════════

_scheduler: Optional[BackgroundScheduler] = None


def start_scheduler(timezone: str = "Asia/Kolkata"):
    """
    Start the APScheduler BackgroundScheduler.

    Two jobs:
    - daily_pattern_push: 7 AM daily, misfire_grace_time=3600 (1hr grace)
    - weekly_story_cache: Sunday 2 AM

    Default timezone is IST — Thine is built for Indian founders.
    """
    global _scheduler

    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)

    _scheduler = BackgroundScheduler(timezone=timezone)

    _scheduler.add_job(
        daily_pattern_push,
        "cron",
        hour=7,
        minute=0,
        id="daily_pattern_push",
        replace_existing=True,
        misfire_grace_time=3600,  # If server was down at 7 AM, run when it starts (within 1 hour)
        name="Thine Morning Pattern Push",
    )

    _scheduler.add_job(
        weekly_story_cache,
        "cron",
        day_of_week="sun",
        hour=2,
        minute=0,
        id="weekly_story_cache",
        replace_existing=True,
        misfire_grace_time=7200,
        name="Thine Weekly Story Cache",
    )

    _scheduler.start()
    logger.info(f"Scheduler started (timezone: {timezone})")
    logger.info("  → Daily pattern push at 07:00")
    logger.info("  → Weekly story cache on Sunday at 02:00")


def stop_scheduler():
    """Shut down the scheduler gracefully."""
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped.")
    _scheduler = None


def trigger_now(job_id: str):
    """
    Trigger a scheduled job immediately (for testing/admin use).
    Valid job_ids: "daily_pattern_push", "weekly_story_cache"
    """
    global _scheduler
    if not _scheduler:
        logger.warning("Scheduler not running.")
        return

    job = _scheduler.get_job(job_id)
    if job:
        job.modify(next_run_time=datetime.now())
        logger.info(f"Job '{job_id}' triggered immediately.")
    else:
        logger.warning(f"Job '{job_id}' not found.")


def get_story_cache() -> Optional[dict]:
    """Return the cached story without rebuilding."""
    if STORY_CACHE_FILE.exists():
        return json.loads(STORY_CACHE_FILE.read_text())
    return None
