"""
Voice Agent for Thine.
Uses Murf API for humanised Indian voice.
Manages morning call flow, records conversation, triggers analysis.
"""

import os
import json
import httpx
import asyncio
from pathlib import Path
from datetime import datetime, date
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

router = APIRouter(prefix="/api/voice", tags=["Voice Agent"])

# ── OpenAI TTS config — warm empathetic female voice ──
OPENAI_TTS_MODEL = "tts-1"       # fast TTS model
OPENAI_TTS_VOICE = "nova"        # nova — warm, empathetic female voice
OPENAI_TTS_URL   = "https://api.openai.com/v1/audio/speech"

# Conversation storage (in production: use DB)
CONVERSATIONS_DIR = Path(__file__).parent / "conversations"
CONVERSATIONS_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════
#  OPENAI TTS
# ══════════════════════════════════
async def text_to_speech(text: str, api_key: str) -> bytes:
    """Convert text to speech using OpenAI TTS API.
    Uses 'nova' voice — warm, empathetic female.
    Returns raw MP3 audio bytes.
    """
    if not api_key:
        raise Exception("No API key for TTS")

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            OPENAI_TTS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": OPENAI_TTS_MODEL,
                "voice": OPENAI_TTS_VOICE,
                "input": text,
                "response_format": "mp3",
                "speed": 0.95,
            }
        )

    if resp.status_code != 200:
        err = resp.text[:200]
        print(f"[Thine] OpenAI TTS error ({resp.status_code}): {err}")
        raise Exception(f"OpenAI TTS error: {err}")

    if len(resp.content) > 0:
        return resp.content

    raise Exception("Empty audio from OpenAI TTS")


# ══════════════════════════════════
#  CONVERSATION STORAGE
# ══════════════════════════════════
def get_today_convo_path() -> Path:
    today = date.today().isoformat()
    return CONVERSATIONS_DIR / f"morning_call_{today}.json"


def load_today_conversation() -> Dict[str, Any]:
    path = get_today_convo_path()
    if path.exists():
        return json.loads(path.read_text())
    return {
        "date": date.today().isoformat(),
        "started_at": None,
        "completed": False,
        "turns": [],
        "analysis": None,
    }


def save_conversation(convo: Dict[str, Any]):
    path = get_today_convo_path()
    path.write_text(json.dumps(convo, indent=2))


def append_turn(role: str, text: str):
    convo = load_today_conversation()
    if convo["started_at"] is None:
        convo["started_at"] = datetime.now().isoformat()
    convo["turns"].append({
        "role": role,  # "thine" or "user"
        "text": text,
        "timestamp": datetime.now().isoformat(),
    })
    save_conversation(convo)
    return convo


# ══════════════════════════════════
#  MORNING CALL SCRIPTS
# ══════════════════════════════════
def build_opening_script(user_name: str = "friend") -> str:
    hour = datetime.now().hour
    if hour < 9:
        greeting = "Good early morning"
    elif hour < 12:
        greeting = "Good morning"
    else:
        greeting = "Hey"

    return f"""{greeting}, {user_name}. It's Thine. 

How are you feeling this morning? Take a moment — I genuinely want to know. 
Are you energised and ready, or is today already feeling heavy before it's begun?"""


FOLLOW_UP_PROMPTS = {
    "energized": "That's great to hear. What's the one thing you're most excited to tackle today?",
    "tired": "That's okay. Some of our best thinking happens in the quiet of a slow morning. What's weighing on you right now?",
    "anxious": "I hear that. Let's take it one thing at a time. What feels most uncertain right now?",
    "neutral": "Fair enough. What's on your plate today — what are you walking into?",
    "default": "Tell me more about that. What's on your mind as you start today?"
}


# ══════════════════════════════════
#  OPENAI CONVERSATION ENGINE
# ══════════════════════════════════
async def get_thine_response(
    api_key: str,
    conversation_turns: List[Dict],
    user_message: str,
    is_morning_call: bool = True
) -> str:
    """Generate Thine's next response in the morning call."""

    system_prompt = """You are Thine — a deeply perceptive, warm AI co-founder speaking to a founder in their morning call. 
You speak like a trusted co-founder who genuinely knows them — not a therapist, not a chatbot.

Your voice is:
- Warm but direct. You don't fluff.
- Curious. You ask one question at a time, never two.
- Perceptive. You read between the lines of what they say.
- Grounding. When they're scattered, you bring them back to the one thing.
- Brief in calls. Your responses are 2-4 sentences max unless they need more.

You are having a morning check-in call. Your goal:
1. Understand how they're feeling
2. Help them name the one thing that matters most today
3. Surface one thing they might be avoiding
4. End with a question they carry into their day

IMPORTANT:
- Respond in a natural speaking voice — no bullet points, no headers.
- Never say "I understand" or "That makes sense" or "Great".
- When they've shared enough, wrap up warmly and tell them you'll send a written brief.
- Keep responses conversational and under 60 words unless they need emotional support."""

    messages = [{"role": "system", "content": system_prompt}]

    # Add conversation history
    for turn in conversation_turns[-10:]:  # Last 10 turns
        role = "assistant" if turn["role"] == "thine" else "user"
        messages.append({"role": role, "content": turn["text"]})

    # Add current user message
    messages.append({"role": "user", "content": user_message})

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o",
                "messages": messages,
                "temperature": 0.8,
                "max_tokens": 200
            }
        )

    if resp.status_code != 200:
        raise HTTPException(400, resp.json().get("error", {}).get("message", "OpenAI error"))

    return resp.json()["choices"][0]["message"]["content"].strip()


async def analyse_morning_call(api_key: str, conversation: Dict[str, Any]) -> Dict[str, Any]:
    """After the call ends, analyse it and produce a written brief."""

    transcript = "\n".join([
        f"{'Thine' if t['role'] == 'thine' else 'Founder'}: {t['text']}"
        for t in conversation["turns"]
    ])

    prompt = f"""You are Thine. You just finished a morning check-in call with a founder. 
Here is the full transcript:

{transcript}

Analyse this conversation and produce a structured morning brief. Respond ONLY in valid JSON (no markdown):
{{
  "mood": "1-2 word emotional state: e.g. 'cautiously optimistic', 'scattered but energised', 'anxious', 'focused'",
  "energy_level": "low|medium|high",
  "key_themes": ["Theme 1 that came up", "Theme 2", "Theme 3"],
  "what_they_said_vs_meant": "What they said on the surface vs what they actually revealed. Be specific and perceptive.",
  "focus_for_today": "The ONE thing that emerged from the conversation as most important today.",
  "watch_out_for": "The pattern, distraction, or avoidance you noticed in the conversation.",
  "suggested_day_structure": "A 3-4 sentence recommended approach to their day based on their mood and what they shared.",
  "question_to_carry": "One question that emerged from the conversation that they should sit with today.",
  "closing_note": "A warm 1-sentence note from Thine. Like a co-founder who listened well."
}}"""

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 1000
            }
        )

    if resp.status_code != 200:
        raise HTTPException(400, "Analysis failed")

    raw = resp.json()["choices"][0]["message"]["content"].strip()
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(cleaned)


# ══════════════════════════════════
#  API ROUTES
# ══════════════════════════════════

class StartCallRequest(BaseModel):
    api_key: str = ""
    user_name: Optional[str] = "friend"

class UserTurnRequest(BaseModel):
    api_key: str
    user_message: str

class EndCallRequest(BaseModel):
    api_key: str


@router.post("/start")
async def start_morning_call(req: StartCallRequest):
    """Start the morning call — returns opening text + audio."""
    opening_text = build_opening_script(req.user_name)

    # Save Thine's opening turn
    append_turn("thine", opening_text)

    # Generate audio via OpenAI TTS
    audio_b64 = None
    if req.api_key:
        try:
            audio_bytes = await text_to_speech(opening_text, req.api_key)
            import base64
            audio_b64 = base64.b64encode(audio_bytes).decode()
        except Exception as e:
            print(f"[Thine] TTS error: {e}")

    return {
        "text": opening_text,
        "audio_base64": audio_b64,
        "call_started": True,
    }


@router.post("/respond")
async def user_responds(req: UserTurnRequest):
    """User speaks — Thine responds."""
    convo = load_today_conversation()

    # Save user turn
    append_turn("user", req.user_message)
    convo = load_today_conversation()

    # Check if we should wrap up (after ~6 turns each)
    total_turns = len(convo["turns"])
    should_wrap = total_turns >= 12

    if should_wrap:
        thine_text = "I've got a good picture of your morning. Give me a moment and I'll send your written brief — it'll be ready in the app. Go take on today."
    else:
        thine_text = await get_thine_response(
            req.api_key,
            convo["turns"][:-1],  # exclude the turn we just added
            req.user_message
        )

    # Save Thine's response
    append_turn("thine", thine_text)

    # Generate audio via OpenAI TTS
    audio_b64 = None
    if req.api_key:
        try:
            audio_bytes = await text_to_speech(thine_text, req.api_key)
            import base64
            audio_b64 = base64.b64encode(audio_bytes).decode()
        except Exception as e:
            print(f"[Thine] TTS error: {e}")

    return {
        "text": thine_text,
        "audio_base64": audio_b64,
        "should_wrap": should_wrap,
    }


@router.post("/end")
async def end_call(req: EndCallRequest):
    """End call and trigger analysis."""
    convo = load_today_conversation()
    convo["completed"] = True

    analysis = await analyse_morning_call(req.api_key, convo)
    convo["analysis"] = analysis
    save_conversation(convo)

    return {
        "completed": True,
        "analysis": analysis,
        "turns": len(convo["turns"]),
    }


@router.get("/today")
async def get_today_call():
    """Get today's call state and analysis if done."""
    convo = load_today_conversation()
    return convo


@router.post("/reset")
async def reset_today_call():
    """Reset today's call so user can start a fresh one."""
    path = get_today_convo_path()
    if path.exists():
        path.unlink()
    return {"reset": True, "date": date.today().isoformat()}


@router.get("/history")
async def get_call_history():
    """Get list of past morning calls."""
    calls = []
    for f in sorted(CONVERSATIONS_DIR.glob("morning_call_*.json"), reverse=True)[:30]:
        try:
            data = json.loads(f.read_text())
            calls.append({
                "date": data.get("date"),
                "completed": data.get("completed", False),
                "turns": len(data.get("turns", [])),
                "mood": data.get("analysis", {}).get("mood") if data.get("analysis") else None,
            })
        except Exception:
            pass
    return calls


@router.post("/tts")
async def tts_endpoint(req: dict):
    """Direct TTS endpoint for any text."""
    text = req.get("text", "")
    api_key = req.get("api_key", "")
    if not text:
        raise HTTPException(400, "text is required")
    if not api_key:
        raise HTTPException(400, "api_key is required")
    audio_bytes = await text_to_speech(text, api_key)
    return StreamingResponse(
        iter([audio_bytes]),
        media_type="audio/mpeg",
        headers={"Content-Disposition": "attachment; filename=thine_voice.mp3"}
    )
