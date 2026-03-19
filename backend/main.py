"""
Thine API — FastAPI Application.

The main orchestration layer. Imports existing routers (voice, emotion_graph,
chat, google_auth) and adds new endpoints for memory, onboarding, ingestion,
pattern detection, Story, and admin.

Startup: scheduler begins. Shutdown: scheduler stops.
Run with: uvicorn main:app --reload --port 8000
"""

import json
import os
import logging
from pathlib import Path
from datetime import datetime, date
from contextlib import asynccontextmanager
from typing import Optional
import asyncio
from event_broker import listen_for_events, publish_event
from trigger_engine import evaluate_calendar_fatigue, evaluate_sentiment_drop

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# ── Logging ──
logging.basicConfig(level=logging.INFO, format="[Thine] %(message)s")
logger = logging.getLogger("thine")

# ── Existing routers ──
from google_auth import router as google_auth_router
from integrations import gather_professional_data, format_for_prompt
from voice_stream import router as voice_stream_router
from emotion_graph import router as emotion_router
from chat import router as chat_router
from webhooks import router as webhooks_router
from desktop_sync import router as desktop_sync_router

# ── New services ──
from memory_service import (
    parse_whatsapp, parse_slack_zip, chunk_messages, ingest_chunks,
    retrieve_relevant_memories, ONBOARDING_QUESTIONS, get_onboarding_status,
    store_onboarding_answer, get_memory_stats, load_memories,
)
from emotion_service import (
    generate_weekly_pattern, build_full_story, GOEMOTIONS,
)
from scheduler import (
    start_scheduler, stop_scheduler, save_config, load_config,
    inject_proactive_message, trigger_now, get_story_cache,
)


# ══════════════════════════════════
#  LIFESPAN — scheduler start/stop
# ══════════════════════════════════



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start Event Listeners on startup."""
    logger.info("Starting Thine Event-Driven Engine...")
    
    # Start background listeners
    task1 = asyncio.create_task(listen_for_events("meeting_ended", evaluate_calendar_fatigue))
    task2 = asyncio.create_task(listen_for_events("ambient_ingested", evaluate_sentiment_drop))
    
    yield
    
    # Cleanup
    task1.cancel()
    task2.cancel()
    logger.info("Thine Event Engine stopped.")


app = FastAPI(title="Thine API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount routers ──
app.include_router(google_auth_router)
app.include_router(voice_stream_router)
app.include_router(emotion_router)
app.include_router(chat_router)
app.include_router(webhooks_router)
app.include_router(desktop_sync_router)

# ── Static files ──
frontend_path = Path(__file__).parent.parent / "frontend"
static_path = frontend_path / "static"
static_path.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

# ── OpenAI key from .env ──
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# ══════════════════════════════════
#  SERVE FRONTEND
# ══════════════════════════════════

@app.get("/")
async def serve_frontend():
    return FileResponse(str(frontend_path / "templates" / "index.html"))


# ══════════════════════════════════
#  CONFIG
# ══════════════════════════════════

class ConfigKeyRequest(BaseModel):
    api_key: str
    timezone: Optional[str] = "Asia/Kolkata"


@app.get("/api/config")
async def get_config():
    """Provide config to frontend — key loaded from .env."""
    return {
        "has_key": bool(OPENAI_API_KEY),
        "api_key": OPENAI_API_KEY,
    }


@app.post("/api/config/key")
async def set_config_key(req: ConfigKeyRequest):
    """Save API key and timezone. Restart scheduler with new timezone."""
    if not req.api_key.startswith("sk-"):
        raise HTTPException(400, "API key must start with 'sk-'")

    save_config(req.api_key, req.timezone or "Asia/Kolkata")

    # Restart scheduler with new timezone
    stop_scheduler()
    start_scheduler(timezone=req.timezone or "Asia/Kolkata")

    return {"saved": True}

# ══════════════════════════════════
#  ONBOARDING
# ══════════════════════════════════

@app.get("/api/onboarding/questions")
async def onboarding_questions():
    """Return all 8 onboarding questions."""
    return {
        "questions": [
            {"id": q["id"], "question": q["question"], "hint": q["hint"]}
            for q in ONBOARDING_QUESTIONS
        ]
    }


class OnboardingAnswerRequest(BaseModel):
    api_key: Optional[str] = ""
    question_id: str
    answer: str

@app.post("/api/ingest/whatsapp")
async def ingest_whatsapp(
    file: UploadFile = File(...),
    api_key: str = Form(""),
):
    """Ingest a WhatsApp export .txt file into the memory store."""
    key = api_key or OPENAI_API_KEY
    if not key:
        raise HTTPException(400, "API key required")

    raw = (await file.read()).decode("utf-8", errors="ignore")
    
    from memory_service import parse_whatsapp, chunk_messages, ingest_chunks
    messages = parse_whatsapp(raw)

    if not messages:
        raise HTTPException(422, "No messages found. Ensure this is a WhatsApp export.")

    chunks = chunk_messages(messages)
    
    # Push straight to the Temporal Knowledge Graph
    stored = await ingest_chunks(
        key, chunks, source="whatsapp",
        metadata={"filename": file.filename},
    )

    return {
        "success": True,
        "messages_parsed": len(messages),
        "chunks_stored": stored,
        "source": "whatsapp",
    }

@app.post("/api/onboarding/answer")
async def onboarding_answer(req: OnboardingAnswerRequest):
    """Store an onboarding answer as a high-priority memory."""
    key = req.api_key or OPENAI_API_KEY
    if not key:
        raise HTTPException(400, "API key required")

    if len(req.answer.strip()) < 10:
        raise HTTPException(400, "Please write at least a couple of sentences.")

    stored = await store_onboarding_answer(key, req.question_id, req.answer)

    if not stored:
        raise HTTPException(400, f"Unknown question ID: {req.question_id}")

    # Find next unanswered question
    status = get_onboarding_status()
    answered = set(status.get("answered", []))
    next_q = None
    for q in ONBOARDING_QUESTIONS:
        if q["id"] not in answered:
            next_q = {"id": q["id"], "question": q["question"], "hint": q["hint"]}
            break

    return {
        "stored": True,
        "question_id": req.question_id,
        "next_question": next_q,
        "completed": len(answered) >= len(ONBOARDING_QUESTIONS),
    }


@app.get("/api/onboarding/status")
async def onboarding_status():
    """Return onboarding completion status."""
    status = get_onboarding_status()
    answered = status.get("answered", [])
    total = len(ONBOARDING_QUESTIONS)
    return {
        "total": total,
        "answered": len(answered),
        "completed": len(answered) >= total,
        "answered_ids": answered,
        "percent": round(len(answered) / total * 100) if total else 0,
    }


# ══════════════════════════════════
#  PATTERN (Proactive Insight)
# ══════════════════════════════════

class PatternRunRequest(BaseModel):
    api_key: Optional[str] = ""


@app.post("/api/pattern/run")
async def run_pattern(req: PatternRunRequest):
    """Run the proactive pattern engine and inject insight into chat."""
    key = req.api_key or OPENAI_API_KEY
    if not key:
        raise HTTPException(400, "API key required")

    pattern = await generate_weekly_pattern(key)

    if not pattern or not pattern.get("message"):
        return {"message": None, "reason": "Not enough data yet"}

    inject_proactive_message(pattern)

    return {
        "message": pattern["message"],
        "dominant_emotion": pattern.get("dominant_emotion"),
        "emotion_color": pattern.get("emotion_color"),
        "top_topics": pattern.get("top_topics", []),
        "open_loops": pattern.get("open_loops", []),
        "injected": True,
    }


# ══════════════════════════════════
#  STORY
# ══════════════════════════════════

class StoryBuildRequest(BaseModel):
    api_key: Optional[str] = ""
    force_rebuild: Optional[bool] = False


@app.post("/api/story/build")
async def build_story(req: StoryBuildRequest):
    """Build or return cached Story timeline."""
    key = req.api_key or OPENAI_API_KEY
    if not key:
        raise HTTPException(400, "API key required")

    # Check cache (< 24h old)
    if not req.force_rebuild:
        cache = get_story_cache()
        if cache and cache.get("generated_at"):
            try:
                gen_time = datetime.fromisoformat(cache["generated_at"])
                age_hours = (datetime.now() - gen_time).total_seconds() / 3600
                if age_hours < 24:
                    return {
                        "weeks": cache.get("weeks", []),
                        "from_cache": True,
                        "age_hours": round(age_hours, 1),
                    }
            except Exception:
                pass

    # Build fresh
    story = await build_full_story(key)

    # Write cache
    cache_path = Path(__file__).parent / "memory_store" / "story_cache.json"
    cache_path.parent.mkdir(exist_ok=True)
    cache_path.write_text(json.dumps({
        "weeks": story,
        "generated_at": datetime.now().isoformat(),
        "weeks_built": len(story),
    }, indent=2))

    return {
        "weeks": story,
        "from_cache": False,
        "weeks_built": len(story),
    }


@app.get("/api/story/cache")
async def story_cache():
    """Return cached story without rebuilding."""
    cache = get_story_cache()
    if cache:
        return cache
    return {"weeks": [], "generated_at": None}


# ══════════════════════════════════
#  MEMORY DEBUG
# ══════════════════════════════════

class MemorySearchRequest(BaseModel):
    api_key: Optional[str] = ""
    query: str
    top_k: Optional[int] = 6


@app.post("/api/memory/search")
async def memory_search(req: MemorySearchRequest):
    """Search memory store by semantic similarity."""
    key = req.api_key or OPENAI_API_KEY
    if not key:
        raise HTTPException(400, "API key required")

    result_block = await retrieve_relevant_memories(key, req.query, req.top_k or 6)
    stats = get_memory_stats()

    return {
        "query": req.query,
        "total_memories": stats["total"],
        "result_block": result_block,
    }


@app.get("/api/memory/stats")
async def memory_stats():
    """Return memory store statistics."""
    return get_memory_stats()


# ══════════════════════════════════
#  ADMIN
# ══════════════════════════════════

class AdminTriggerRequest(BaseModel):
    api_key: Optional[str] = ""


@app.post("/api/admin/trigger-pattern")
async def admin_trigger_pattern(req: AdminTriggerRequest):
    """Manually trigger the daily pattern push job."""
    key = req.api_key or OPENAI_API_KEY
    if key:
        save_config(key)
    trigger_now("daily_pattern_push")
    return {
        "triggered": True,
        "note": "Job queued — check /api/chat/today in ~30 seconds",
    }


@app.post("/api/admin/seed-demo")
async def seed_demo_data():
    """Seed exhaustive demo data for testing — 12 days of chats, morning calls, proactive messages, onboarding."""
    from datetime import timedelta
    import random

    today = date.today()
    chats_dir = Path(__file__).parent / "chats"
    convos_dir = Path(__file__).parent / "conversations"
    chats_dir.mkdir(exist_ok=True)
    convos_dir.mkdir(exist_ok=True)

    # ── Sample conversations (realistic founder life) ──
    DEMO_CONVERSATIONS = [
        [
            ("user", "I've been thinking about whether we should pivot the product or double down on what we have."),
            ("thine", "That's the question that separates builders from dreamers. What's pulling you toward a pivot — is it the numbers, or the gut feeling?"),
            ("user", "Both honestly. Our retention is decent but not great. 40% month-over-month. And I keep seeing competitors solve the problem differently."),
            ("thine", "40% retention isn't bad for your stage, but it's not the kind of number that lets you sleep well either. Here's what I'd push on — are the 40% who stay *obsessed*, or just satisfied?"),
            ("user", "Some are obsessed. Maybe 15% of total users are power users who log in daily."),
            ("thine", "That 15% is your signal. Talk to five of them this week. Not a survey — a real conversation. Ask them what they'd lose if the product disappeared tomorrow. If they hesitate, you have your answer about the pivot."),
            ("user", "That's a good framework. I've been avoiding those calls because I'm afraid of what they'll say."),
            ("thine", "The avoidance is data too. What specifically are you afraid of hearing?"),
            ("user", "That we built the wrong thing. That the last 14 months were a waste."),
            ("thine", "Fourteen months of learning what doesn't work isn't waste — it's the foundation of knowing what does. The question isn't whether those months mattered. It's whether you're willing to let them inform your next move instead of anchoring you to the current one."),
        ],
        [
            ("user", "Arjun and I had a really tough conversation last night about equity."),
            ("thine", "Equity conversations between co-founders are rarely about the numbers. What was the real tension underneath?"),
            ("user", "He feels like he's doing more of the technical work but we split 50-50. I do all the fundraising and BD."),
            ("thine", "That's a classic misperception — each person sees 80% of their own contribution and 50% of the other's. What did you say when he brought it up?"),
            ("user", "I got defensive. Told him fundraising is harder than he thinks. Not my best moment."),
            ("thine", "The defensiveness makes sense — it felt like your contribution was being minimized. But here's the deeper question: does Arjun actually want different equity, or does he want to feel *seen* for what he does?"),
            ("user", "Probably the second one. He's never been motivated by money."),
            ("thine", "Then this isn't an equity problem to solve. It's a recognition problem to fix. Before you touch the cap table, try something — next team standup, publicly credit three specific things he built this month. See how that changes the temperature."),
        ],
        [
            ("user", "I need to fire someone for the first time and I feel sick about it."),
            ("thine", "That feeling means you take people seriously. Who is it, and what's led you here?"),
            ("user", "It's Sneha from marketing. She's lovely but she's not performing. Three months of coaching and nothing's changed."),
            ("thine", "Three months of genuine coaching with no improvement is a clear signal. The compassionate thing and the necessary thing are the same thing here — letting her find a role where she can actually succeed."),
            ("user", "I keep putting it off. Every week I find a reason to wait."),
            ("thine", "Every week you wait, you're choosing your comfort over her growth and your team's momentum. When is the latest you could have this conversation and still feel honest about it?"),
            ("user", "This week. Friday."),
            ("thine", "Friday it is. Would it help to talk through exactly what you'll say? The words matter less than you think, but having them ready will let you be present instead of panicking."),
        ],
        [
            ("user", "Had an amazing call with a potential Series A lead."),
            ("thine", "Tell me about it — what made it feel different from the usual investor calls?"),
            ("user", "She actually understood the problem. Like, viscerally. She'd been a founder herself and dealt with the exact pain point we solve."),
            ("thine", "Founder-turned-investor who gets the problem space — that's rare and valuable. What's her timeline looking like?"),
            ("user", "She wants to do due diligence over the next 2 weeks and potentially lead a $3M round."),
            ("thine", "That's exciting. Two things to watch: first, don't let the excitement make you over-accommodate on terms. And second — is she the kind of investor who'll be in the trenches with you, or the kind who writes checks and disappears?"),
            ("user", "Good question. I'll probe that next call. She seems hands-on from what I've heard."),
            ("thine", "Ask her what the worst moment was with her last portfolio company and what she did. Her answer will tell you everything about what kind of board member she'll be."),
        ],
        [
            ("user", "I haven't slept more than 5 hours in two weeks."),
            ("thine", "That's not sustainable, and you know that. What's keeping you up — anxiety, or actual work that needs doing?"),
            ("user", "Both. The launch is in 10 days and there are still critical bugs. I'm coding until 2am most nights."),
            ("thine", "You're in the danger zone where exhaustion starts creating the very bugs you're trying to fix. What happens if you push the launch by one week?"),
            ("user", "We promised the beta users March 25th. Feels wrong to break that."),
            ("thine", "A week-late launch that works is better than an on-time launch that breaks. Your beta users will forgive a delay. They won't forgive a broken product. Which bugs are actually critical, and which ones are perfectionism?"),
            ("user", "Honestly probably half of them are edge cases that won't hit most users."),
            ("thine", "Then ship with the core working perfectly and fix the edges in week two. Tonight, sleep. Not because you deserve rest — because the decisions you're making at 2am on five hours of sleep are worse than no decisions at all."),
        ],
        [
            ("user", "My mentor Meera told me I'm making decisions from fear not conviction."),
            ("thine", "Meera doesn't say things like that casually. What triggered it?"),
            ("user", "I was telling her about how we're building three features at once because I'm afraid competitors will beat us if we don't."),
            ("thine", "So the fear of being beaten is driving the roadmap, not the conviction about what your users actually need. She's right — do you see that?"),
            ("user", "Yeah when you put it that way. We're spreading ourselves thin because I'm scared, not because it's the right strategy."),
            ("thine", "The most successful founders I've seen operate from one conviction at a time. If you had to kill two of those three features and go all-in on one, which would it be?"),
        ],
        [
            ("user", "Rahul mentioned he got a recruiter message from Google. He said it casually but I don't think it was casual."),
            ("thine", "Your instinct is probably right. When engineers mention recruiter messages 'casually,' it's usually a signal. What do you think he's looking for that he might not be getting?"),
            ("user", "Probably recognition. And maybe technical challenge. We've been in firefighting mode for months."),
            ("thine", "Firefighting mode burns out the best engineers fastest because they came for building, not patching. What if you carved out 20% of his time for pure architecture work — the kind of problem-solving that made him join in the first place?"),
            ("user", "That's smart. I could also be more vocal about his contributions to the team."),
            ("thine", "Do both. But do the recognition one today — send him a message right now about something specific he built recently that impressed you. Not tomorrow. Now, while it feels urgent."),
        ],
        [
            ("user", "Feeling really good today. We hit 1000 daily active users for the first time."),
            ("thine", "That's a real milestone — not a vanity number. 1000 people choosing to come back every day means you've built something that matters. How does it feel?"),
            ("user", "Honestly surreal. Six months ago I wasn't sure anyone would use this."),
            ("thine", "Remember this feeling. Write it down somewhere only you'll read. Because there will be weeks ahead where you'll forget what traction feels like, and future-you will need today's evidence."),
            ("user", "That's beautiful advice. I'm going to journal about it tonight."),
            ("thine", "Good. Now — don't let the high make you take your foot off the gas. What turned 800 into 1000? That's the lever you should double down on this week."),
        ],
        [
            ("user", "I'm starting to feel like I don't know what I'm doing. Everyone around me seems so confident."),
            ("thine", "What you're feeling has a name — impostor syndrome — but naming it doesn't make it feel less real. What specifically triggered this today?"),
            ("user", "Went to a founder meetup. Everyone was talking about their growth numbers and strategies so confidently. I felt like a fraud."),
            ("thine", "Here's something founder meetups never tell you: half the people in that room felt the same way, and the other half are performing confidence they don't actually have. What's the thing you're building that none of them are?"),
            ("user", "Fair point. Nobody else is solving this specific problem the way we are."),
            ("thine", "Exactly. Confidence isn't knowing you'll succeed — it's being willing to sit in the uncertainty longer than everyone else. You just described your unique insight. That's not something a fraud has."),
        ],
        [
            ("user", "Had a terrible customer call. They churned and basically told us our product is too complicated."),
            ("thine", "Ouch. That kind of feedback stings especially because there's usually truth in it. Was this a power user or someone who never fully onboarded?"),
            ("user", "They'd been using it for 3 months. Moderate usage. Said they loved the concept but couldn't figure out half the features."),
            ("thine", "Three months of moderate usage followed by churn due to complexity — that's a UX problem, not a product problem. The concept is validated; the execution lost them. How many other users might be silently feeling the same way?"),
            ("user", "Probably a lot. Our feature adoption metrics are honestly terrible for anything beyond the core workflow."),
            ("thine", "Then you don't need more features — you need fewer, better-explained ones. What if you hid 60% of your features and only surfaced them when users were ready? Sometimes the most powerful product decision is subtraction."),
        ],
    ]

    MORNING_CALL_DATA = [
        {
            "turns": [
                {"role": "thine", "text": "Good morning. It's Thine. How are you feeling this morning? Take a moment — I genuinely want to know."},
                {"role": "user", "text": "Honestly feeling a bit overwhelmed. We have the investor pitch tomorrow and I still don't feel prepared."},
                {"role": "thine", "text": "That nervous energy before a big pitch isn't always a bad sign — it means you care about getting it right. What's the one slide you keep second-guessing?"},
                {"role": "user", "text": "The market size slide. I keep going back and forth between TAM numbers."},
                {"role": "thine", "text": "Investors see through inflated TAMs instantly — pick the number you can defend with conviction, even if it's smaller. What's your actual bottoms-up calculation say?"},
                {"role": "user", "text": "Around 800M which feels small compared to what others claim."},
                {"role": "thine", "text": "800M with a clear path to capture is more convincing than 50B pulled from a Gartner report. Lead with the story of why this 800M is inevitable, not why it's big enough. That's your edge."},
            ],
            "analysis": {
                "mood": "anxiously focused",
                "energy_level": "medium",
                "key_themes": ["Investor pitch preparation", "Self-doubt about market sizing", "Desire for conviction"],
                "focus_for_today": "Finalize the pitch deck with authentic numbers rather than inflated ones.",
                "watch_out_for": "Perfectionism on the deck. At some point today, close the laptop and rehearse the story out loud.",
                "question_to_carry": "What's the version of this pitch where I'm not performing confidence, but actually have it?",
                "closing_note": "You know this market better than any investor in that room. Lead with that.",
            },
        },
        {
            "turns": [
                {"role": "thine", "text": "Good morning. It's Thine. How are you feeling this morning?"},
                {"role": "user", "text": "Really good actually. Had a great sleep for the first time in weeks."},
                {"role": "thine", "text": "That's great to hear. What's the one thing you're most excited to tackle today?"},
                {"role": "user", "text": "We're launching the new onboarding flow. I think it's going to cut churn significantly."},
                {"role": "thine", "text": "That's exciting. What metric will tell you by end of week whether it's actually working?"},
                {"role": "user", "text": "Day 1 to day 7 retention. If it goes from 35% to 50% we've won."},
                {"role": "thine", "text": "Clear target, clear timeline. I like it. One thing to watch — don't check the numbers every hour. Give it three full days before drawing conclusions. Meanwhile, what's the biggest risk of the rollout today?"},
                {"role": "user", "text": "There's a bug we patched last night that could break the sign-up on Android. Rahul's monitoring it."},
                {"role": "thine", "text": "Good that Rahul's on it. Trust him today and focus your own energy on making sure the team feels calm about the launch — that's your job today."},
            ],
            "analysis": {
                "mood": "energised and focused",
                "energy_level": "high",
                "key_themes": ["New feature launch", "Retention metrics", "Team trust"],
                "focus_for_today": "Launch the new onboarding flow and resist the urge to micromanage the monitoring.",
                "watch_out_for": "Checking metrics obsessively instead of letting the data accumulate.",
                "question_to_carry": "How do I show my team I trust them today, not just say it?",
                "closing_note": "This is what building looks like. Go make it happen.",
            },
        },
        {
            "turns": [
                {"role": "thine", "text": "Hey. It's Thine. How are you feeling this morning?"},
                {"role": "user", "text": "Low. My co-founder and I aren't on the same page about the direction of the product and it's eating at me."},
                {"role": "thine", "text": "That weight is real. When did you first notice the misalignment — was it sudden or has it been building?"},
                {"role": "user", "text": "Been building for weeks. He wants to go enterprise, I want to stay consumer. We keep dancing around it."},
                {"role": "thine", "text": "Dancing around a fundamental strategic disagreement is more damaging than actually having the hard conversation. What's stopping you from putting it on the table directly?"},
                {"role": "user", "text": "I'm afraid it could break the partnership. We've been friends for 12 years."},
                {"role": "thine", "text": "The partnership is already breaking — it's just breaking silently. Twelve years of friendship deserves the respect of honesty, not the comfort of avoidance. Could you block two hours this week, just the two of you, no agenda except this one question?"},
            ],
            "analysis": {
                "mood": "heavy and conflicted",
                "energy_level": "low",
                "key_themes": ["Co-founder misalignment", "Enterprise vs consumer strategy", "Fear of confrontation"],
                "focus_for_today": "Schedule the honest conversation with Arjun this week. Not next week. This week.",
                "watch_out_for": "Using busyness as an excuse to postpone the difficult conversation another week.",
                "question_to_carry": "What would I want Arjun to say to me if our roles were reversed?",
                "closing_note": "The hardest conversations are usually the ones most worth having. You already know this.",
            },
        },
    ]

    seeded = {"chats": 0, "morning_calls": 0, "proactive_messages": 0}

    # Seed 12 days of chat data
    for day_idx in range(12):
        day = today - timedelta(days=day_idx)
        day_str = day.isoformat()
        chat_path = chats_dir / f"chat_{day_str}.json"

        if chat_path.exists():
            continue

        # Pick conversation(s) for this day
        conv_idx = day_idx % len(DEMO_CONVERSATIONS)
        conv = DEMO_CONVERSATIONS[conv_idx]

        messages = []

        # Add proactive message on some days
        if day_idx in [0, 2, 5, 8]:
            proactive_texts = [
                "I noticed something. Over the past few days, you've mentioned Arjun three separate times — each time with a mix of frustration and deep respect. That tension usually means something important is unsaid between you two. What haven't you told him yet?",
                "Something caught my attention. You've talked about 'not having enough time' four times this week, but each time it was about a different thing. I don't think time is what's actually scarce — it might be clarity about what deserves it. What would you drop if you could only keep three things on your plate?",
                "I noticed something. Your energy shifts noticeably when you talk about the product versus when you talk about fundraising. With the product, there's excitement and precision. With fundraising, there's performance and exhaustion. Is there a way to bring more of yourself to the investor conversations?",
                "Something caught my attention. You mentioned wanting to 'break the pattern' of overcommitting twice this week, but then took on two new things the same day. I'm not judging — I'm curious. What makes the pattern so hard to interrupt in the moment?",
            ]
            messages.append({
                "role": "thine",
                "content": proactive_texts[day_idx // 3 % len(proactive_texts)],
                "timestamp": f"{day_str}T07:15:00",
                "proactive": True,
                "emotion": ["curiosity", "caring", "realisation", "optimism"][day_idx // 3 % 4],
                "emotion_color": ["#7ea8b8", "#7eb89e", "#a8a87e", "#9ebc7e"][day_idx // 3 % 4],
                "topics": [
                    ["co-founder dynamics", "unspoken tension"],
                    ["time management", "clarity"],
                    ["energy patterns", "authenticity"],
                    ["self-patterns", "overcommitting"],
                ][day_idx // 3 % 4],
            })
            seeded["proactive_messages"] += 1

        base_hour = 9
        for i, (role, text) in enumerate(conv):
            ts = f"{day_str}T{base_hour + i // 2:02d}:{(i % 2) * 30:02d}:00"
            msg = {"role": role, "content": text, "timestamp": ts}
            if role == "thine":
                msg["role"] = "thine"
            messages.append(msg)

        # Add context summary
        summaries = [
            "Founder wrestled with pivot decision. Key insight: the 15% power users are the signal. Planning user interviews.",
            "Difficult co-founder equity conversation. Real issue is recognition not compensation. Action: public credit in standup.",
            "First firing decision. Three months of coaching with no improvement. Committed to having the conversation Friday.",
            "Exciting Series A lead call — founder-turned-investor who gets the problem. $3M round potential in 2 weeks.",
            "Sleep deprivation at critical point. Launch in 10 days. Agreed to ship core features and fix edges in week two.",
            "Mentor feedback hit hard — decisions driven by fear not conviction. Agreed to kill two of three features.",
            "Retention engineer may be flight risk. Plan: 20% architecture time + immediate recognition message.",
            "Hit 1000 DAU milestone. Surreal feeling. Journaling about it tonight. Doubling down on growth lever.",
            "Impostor syndrome after founder meetup. Reframe: willingness to sit in uncertainty is the real confidence.",
            "Customer churn due to complexity. Product needs subtraction not addition. Considering hiding 60% of features.",
        ]

        chat = {
            "date": day_str,
            "messages": messages,
            "context_summary": summaries[conv_idx % len(summaries)],
        }
        chat_path.write_text(json.dumps(chat, indent=2))
        seeded["chats"] += 1

    # Seed 3 morning calls
    for call_idx, call_data in enumerate(MORNING_CALL_DATA):
        day = today - timedelta(days=call_idx * 3)
        day_str = day.isoformat()
        convo_path = convos_dir / f"morning_call_{day_str}.json"

        if convo_path.exists():
            continue

        turns_with_ts = []
        for i, turn in enumerate(call_data["turns"]):
            turns_with_ts.append({
                **turn,
                "timestamp": f"{day_str}T07:{10 + i * 3:02d}:00",
            })

        convo = {
            "date": day_str,
            "started_at": f"{day_str}T07:10:00",
            "completed": True,
            "turns": turns_with_ts,
            "analysis": call_data["analysis"],
        }
        convo_path.write_text(json.dumps(convo, indent=2))
        seeded["morning_calls"] += 1

    # Seed onboarding answers (first 4 answered)
    from memory_service import ONBOARDING_QUESTIONS, get_onboarding_status, add_memory

    status = get_onboarding_status()
    demo_answers = {
        "origin_story": "It was 2 AM and I was helping a friend debug a workflow problem at his startup. I realized we were doing the same thing — juggling twelve tools, none of which talked to each other, and the actual thinking was happening in WhatsApp threads and voice notes. I thought: what if there was something that held all of this — not just the tasks, but the context, the emotions, the patterns? That's when the idea for Thine was born. Not from a market gap analysis, but from exhaustion.",
        "mentor_conversation": "Meera told me once: 'You're building for the person you wish existed in your life at 23.' That changed everything. I stopped thinking about TAM and started thinking about the founder who's lying awake at 1 AM wondering if they're making the right call. She also said: 'The best products don't just solve problems — they see people.' That's been my north star ever since.",
        "core_fear": "That I'll spend my best years building something nobody remembers. Not that the company fails — failure I can metabolize. What terrifies me is irrelevance. Building something technically interesting that doesn't actually change how someone experiences their life. That I'll look back and realize I optimized for metrics instead of meaning.",
        "key_relationships": "Arjun is my co-founder and my oldest friend. He's the person who makes me better at thinking but sometimes worse at deciding — we can debate forever. Priya is our lead investor — she's tough, sometimes absent, but when she's there, her clarity is extraordinary. Rahul is our lead engineer — quietly exceptional, and I worry I don't tell him enough. Meera is my mentor — she asks the questions I'm avoiding. My mom is the one person who doesn't care about the startup at all, and that's exactly why I need her.",
    }

    for qid, answer in demo_answers.items():
        if qid in status.get("answered", []):
            continue
        for q in ONBOARDING_QUESTIONS:
            if q["id"] == qid:
                add_memory(
                    summary=f"[Onboarding — {q['memory_tag']}] {answer[:300]}",
                    raw_text=f"Q: {q['question']}\nA: {answer}",
                    source="onboarding",
                    embedding=[],
                    metadata={"priority": "high", "question_id": qid, "memory_tag": q["memory_tag"]},
                )
                break

    onboard_status = get_onboarding_status()
    onboard_status["answered"] = list(demo_answers.keys())
    from memory_service import _save_onboarding_status
    _save_onboarding_status(onboard_status)

    return {
        "seeded": True,
        **seeded,
        "onboarding_answers": len(demo_answers),
        "note": "Refresh the page to see all demo data.",
    }


# ══════════════════════════════════
#  EXISTING ENDPOINTS (preserved)
# ══════════════════════════════════

import httpx


async def call_openai(api_key: str, messages: list,
                      temperature: float = 0.85,
                      max_tokens: int = 1200) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o",
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
    if resp.status_code != 200:
        err = resp.json().get("error", {}).get("message", "OpenAI API error")
        raise HTTPException(status_code=400, detail=err)
    return resp.json()["choices"][0]["message"]["content"].strip()


def parse_json(raw: str) -> dict:
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(cleaned)


class MorningBriefRequest(BaseModel):
    api_key: str
    open_loops: str
    top_priority: str
    energy_level: str
    context: Optional[str] = ""


@app.post("/api/morning-brief")
async def morning_brief(req: MorningBriefRequest):
    pro_data = gather_professional_data()
    pro_text = format_for_prompt(pro_data)

    prompt = f"""You are Thine — a deeply perceptive AI co-founder. It's early morning.

═══ PROFESSIONAL DATA ═══
{pro_text}

═══ MANUAL INPUT ═══
OPEN LOOPS: "{req.open_loops}"
TOP PRIORITY: "{req.top_priority}"
ENERGY: "{req.energy_level}"
CONTEXT: "{req.context}"

Respond ONLY in valid JSON (no markdown):
{{
  "greeting": "Single warm line referencing something specific.",
  "energy_read": "Read on their energy + specific pacing recommendation.",
  "focus": "The ONE thing to protect today.",
  "calendar_intel": [{{"meeting": "", "time": "", "prep_needed": "", "watch_for": ""}}],
  "email_triage": [{{"thread": "", "from": "", "priority": "urgent|today|can-wait", "suggested_action": ""}}],
  "team_threads": [{{"thread": "", "who": "", "action": "", "urgency": "now|today|this-week"}}],
  "watch_out": "One specific attention-stealer today.",
  "open_loops": ["Loop 1 as action", "Loop 2", "Loop 3"],
  "day_structure": "Recommended flow for today.",
  "question_of_the_day": "One decision-changing question to carry.",
  "closing": "One sentence from a co-founder who knows them."
}}
Set arrays to [] if no data."""

    raw = await call_openai(req.api_key, [{"role": "user", "content": prompt}],
                            max_tokens=2000)
    return parse_json(raw)


class MeetingMemoryRequest(BaseModel):
    api_key: str
    transcript: str
    meeting_type: str
    your_role: str


@app.post("/api/meeting-memory")
async def meeting_memory(req: MeetingMemoryRequest):
    prompt = f"""You are Thine. A founder finished a {req.meeting_type}. They are {req.your_role}.

Transcript:
\"\"\"{req.transcript[:6000]}\"\"\"

Respond ONLY in valid JSON (no markdown):
{{
  "tldr": "2-3 sentences — what actually happened including subtext.",
  "decisions_made": ["Decision 1"],
  "action_items": [{{"owner": "", "action": "", "urgency": "today|this week|this month"}}],
  "tensions_noticed": "Unresolved dynamics. Specific.",
  "what_wasnt_said": "The unspoken thing.",
  "follow_up_question": "One question before the next decision.",
  "memory_tag": "4-6 word specific tag."
}}"""
    raw = await call_openai(req.api_key, [{"role": "user", "content": prompt}],
                            max_tokens=1400)
    return parse_json(raw)


class LifeQuestionRequest(BaseModel):
    api_key: str
    current_chapter: str
    recurring_thought: str
    avoiding: str
    depth: str


@app.post("/api/life-questions")
async def life_questions(req: LifeQuestionRequest):
    depth_map = {
        "surface": "Accessible, good conversation questions.",
        "deep": "Need a week of honest reflection.",
        "uncomfortable": "Expose contradictions. The ones people avoid.",
    }
    prompt = f"""You are Thine. Generate precisely targeted life questions.

CHAPTER: "{req.current_chapter}"
RECURRING: "{req.recurring_thought}"
AVOIDING: "{req.avoiding}"
DEPTH: "{req.depth}" — {depth_map.get(req.depth, 'deep')}

Respond ONLY in valid JSON (no markdown):
{{
  "context_reflection": "2 sentences reading between the lines.",
  "questions": [
    {{"question": "", "why_this_matters": "", "sit_with_this": ""}},
    {{"question": "", "why_this_matters": "", "sit_with_this": ""}},
    {{"question": "", "why_this_matters": "", "sit_with_this": ""}},
    {{"question": "", "why_this_matters": "", "sit_with_this": ""}},
    {{"question": "", "why_this_matters": "", "sit_with_this": ""}}
  ],
  "the_one": "Single most important question.",
  "journal_prompt": "Start with 'Write about a time when...'"
}}"""
    raw = await call_openai(req.api_key, [{"role": "user", "content": prompt}])
    return parse_json(raw)


from typing import List


class Person(BaseModel):
    name: str
    role: str
    recent_interactions: str
    how_you_feel_after: str


class RelationshipGraphRequest(BaseModel):
    api_key: str
    people: List[Person]
    context: Optional[str] = ""


@app.post("/api/relationship-graph")
async def relationship_graph(req: RelationshipGraphRequest):
    people_data = "\n".join([
        f"- {p.name} ({p.role}): {p.recent_interactions}. Feel after: {p.how_you_feel_after}"
        for p in req.people
    ])
    prompt = f"""You are Thine, an advanced psychological AI. Analyze this relationship landscape based on recent interactions.

People Data:
{people_data}
Context: "{req.context}"

Plot these people on the Circumplex Model of Emotion. 
- valence_x: -1.0 (Toxic/Negative) to 1.0 (Loving/Positive)
- arousal_y: -1.0 (Calm/Distant/Ghosting) to 1.0 (Intense/Excited/Urgent)

Respond ONLY in valid JSON (no markdown):
{{
  "landscape_summary": "2-3 sentences on the overall social ecosystem.",
  "people": [
    {{
      "name": "Person Name", 
      "energy_type": "energizer|drainer|neutral|complicated", 
      "valence_x": 0.0, 
      "arousal_y": 0.0,
      "insight": "A sharp, 1-sentence psychological observation about this dynamic."
    }}
  ],
  "the_conversation_you_need": "Who I need to talk to right now and exactly what to say.",
  "protect_this": "Which relationship is most valuable right now and why."
}}"""


import os
import random
from neo4j import AsyncGraphDatabase

@app.get("/api/dynamics")
async def get_dynamics_graph():
    """Fetches real relationships from the Neo4j Brain to plot on the UI."""
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    
    if not uri:
        return {"nodes": []}

    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    graph_data = []

    try:
        async with driver.session() as session:
            # Find all unique people who have interacted with "me"
            result = await session.run("""
                MATCH (n:Entity)-[r]-(m:Entity {name: 'me'})
                RETURN n.name AS person, count(r) AS interaction_count
                ORDER BY interaction_count DESC LIMIT 10
            """)
            records = await result.data()
            
            for rec in records:
                person_name = rec["person"].capitalize()
                
                # TEMPORARY MATH: Random coordinates to test the UI
                current_x = random.uniform(-0.8, 0.8)
                current_y = random.uniform(-0.8, 0.8)
                past_x = current_x + random.uniform(-0.3, 0.3)
                past_y = current_y + random.uniform(-0.3, 0.3)
                
                graph_data.append({
                    "id": person_name,
                    "x": current_x,
                    "y": current_y,
                    "prev_x": past_x,
                    "prev_y": past_y,
                    "insight": f"You have {rec['interaction_count']} recent interactions with {person_name}."
                })

        return {"nodes": graph_data}
    except Exception as e:
        print(f"❌ GRAPH API ERROR: {e}")
        return {"nodes": []}
    finally:
        await driver.close()

# ══════════════════════════════════
#  HEALTH
# ══════════════════════════════════

@app.get("/api/health")
async def health():
    stats = get_memory_stats()
    return {
        "status": "ok",
        "product": "Thine",
        "version": "2.0.0",
        "memories": stats["total"],
    }


# ══════════════════════════════════
#  SPA FALLBACK
# ══════════════════════════════════

@app.get("/{path:path}")
async def serve_spa(path: str):
    index = frontend_path / "templates" / "index.html"
    if index.exists():
        return FileResponse(str(index))
    raise HTTPException(404)
