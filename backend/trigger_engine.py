"""
Trigger Engine for Thine.
Listens for events, evaluates anomaly thresholds, and pushes JIT insights.
"""

import logging
from datetime import datetime, timezone
import httpx

from event_broker import listen_for_events
from chat import load_chat, save_chat, get_chat_path
import os
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

logger = logging.getLogger("thine.triggers")

# ══════════════════════════════════
#  TRIGGER A: CALENDAR FATIGUE
# ══════════════════════════════════

async def evaluate_calendar_fatigue(payload: dict):
    """
    Fired when a calendar event ends. 
    Checks if the founder has been in back-to-back meetings for > 3 hours.
    """
    user_id = payload.get("user_id")
    consecutive_hours = payload.get("consecutive_hours", 0)
    next_meeting_in_mins = payload.get("next_meeting_in_mins", 0)
    
    # Threshold: 3+ hours of meetings and a tiny break before the next one
    if consecutive_hours >= 3 and next_meeting_in_mins <= 15:
        logger.info(f"Trigger Fired: Calendar Fatigue detected ({consecutive_hours} hrs)")
        
        insight = (
            f"You've been running on camera for {consecutive_hours} hours straight, "
            f"and you have another one in {next_meeting_in_mins} minutes. "
            f"Walk away from the screen, get water, and don't reply to any Slack messages "
            f"until your adrenaline resets. You are entering the bad-decision zone."
        )
        
        await push_live_insight(insight, emotion_category="caring")


# ══════════════════════════════════
#  TRIGGER B: SENTIMENT DIVERGENCE
# ══════════════════════════════════

async def evaluate_sentiment_drop(payload: dict):
    """
    Fired every time a Slack/Gmail message is ingested.
    Checks if the rolling emotional valence drops sharply.
    """
    sender = payload.get("sender")
    recent_valence = payload.get("current_valence") # from GoEmotions (-1.0 to 1.0)
    baseline_valence = payload.get("baseline_valence") # 30-day moving average
    
    # Threshold: 40% drop in valence compared to the 30-day baseline
    if baseline_valence and recent_valence:
        drop = baseline_valence - recent_valence
        if drop >= 0.4 and recent_valence < -0.2:
            logger.info(f"Trigger Fired: Sentiment Drop detected regarding {sender}")
            
            # Use GPT-4o to write a highly contextual intervention
            prompt = f"""
            You are Thine. The founder's sentiment toward {sender} just dropped significantly 
            (from a baseline of {baseline_valence} down to {recent_valence}).
            
            Write a 2-sentence proactive push message. Name the shift in tone. 
            Tell them to pause before escalating.
            """
            
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]}
                )
            
            insight = resp.json()["choices"][0]["message"]["content"].strip()
            await push_live_insight(insight, emotion_category="realisation")


# ══════════════════════════════════
#  THE PUSH MECHANISM
# ══════════════════════════════════

async def push_live_insight(message: str, emotion_category: str = "neutral"):
    """
    Injects the message directly into the active chat state.
    In a full production app, this would also fire a WebSocket event to update the UI instantly.
    """
    today_str = datetime.now().isoformat()[:10]
    chat = load_chat(today_str)
    
    proactive_msg = {
        "role": "thine",
        "content": f"I noticed something just now. {message}",
        "timestamp": datetime.now().isoformat(),
        "proactive": True,
        "trigger_event": True,
        "emotion_category": emotion_category
    }
    
    chat["messages"].append(proactive_msg)
    save_chat(today_str, chat)
    
    # Optional: Publish to a WebSocket topic so the React frontend updates instantly
    from event_broker import publish_event
    await publish_event("ui_update", {"type": "new_proactive_message", "message": proactive_msg})