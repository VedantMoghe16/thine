"""
Emotion Service for Thine — GoEmotions Classification & Pattern Engine.

Uses Google's GoEmotions taxonomy (28 emotions) mapped to a 2D
valence/arousal coordinate system. GPT-4o-mini classifies with all 28
labels enumerated explicitly (prevents hallucination), temperature 0.1
for determinism.

The ONE-INSIGHT RULE: topic frequency, unresolved loop detection, and
emotion arc are computed separately, then a single synthesis prompt picks
the single most interesting pattern. Digests feel like notifications.
One precise observation feels like a co-founder who was paying attention.
"""

import json
import httpx
from pathlib import Path
from datetime import datetime, timedelta, date
from typing import List, Dict, Optional

# ══════════════════════════════════
#  GoEmotions Taxonomy
#  28 emotions → valence/arousal 2D space
# ══════════════════════════════════

GOEMOTIONS = {
    "admiration":     {"valence": 0.8,  "arousal": 0.3,  "category": "positive",  "color": "#6b9e78"},
    "amusement":      {"valence": 0.9,  "arousal": 0.5,  "category": "positive",  "color": "#8fbc8f"},
    "anger":          {"valence": -0.8, "arousal": 0.9,  "category": "negative",  "color": "#c75050"},
    "annoyance":      {"valence": -0.5, "arousal": 0.4,  "category": "negative",  "color": "#b87070"},
    "approval":       {"valence": 0.6,  "arousal": 0.2,  "category": "positive",  "color": "#7ea87e"},
    "caring":         {"valence": 0.7,  "arousal": 0.1,  "category": "positive",  "color": "#7eb89e"},
    "confusion":      {"valence": -0.2, "arousal": 0.3,  "category": "ambiguous", "color": "#a89e7e"},
    "curiosity":      {"valence": 0.3,  "arousal": 0.5,  "category": "positive",  "color": "#7ea8b8"},
    "desire":         {"valence": 0.5,  "arousal": 0.6,  "category": "ambiguous", "color": "#b89e7e"},
    "disappointment": {"valence": -0.6, "arousal": -0.2, "category": "negative",  "color": "#8e7070"},
    "disapproval":    {"valence": -0.6, "arousal": 0.3,  "category": "negative",  "color": "#a07070"},
    "disgust":        {"valence": -0.8, "arousal": 0.5,  "category": "negative",  "color": "#907050"},
    "embarrassment":  {"valence": -0.5, "arousal": 0.4,  "category": "negative",  "color": "#b08080"},
    "excitement":     {"valence": 0.8,  "arousal": 0.9,  "category": "positive",  "color": "#a0c070"},
    "fear":           {"valence": -0.8, "arousal": 0.8,  "category": "negative",  "color": "#a87ea8"},
    "gratitude":      {"valence": 0.9,  "arousal": 0.2,  "category": "positive",  "color": "#6b9e78"},
    "grief":          {"valence": -0.9, "arousal": -0.4, "category": "negative",  "color": "#7e7ea8"},
    "joy":            {"valence": 0.95, "arousal": 0.7,  "category": "positive",  "color": "#8fbc6b"},
    "love":           {"valence": 0.95, "arousal": 0.5,  "category": "positive",  "color": "#bc8f8f"},
    "nervousness":    {"valence": -0.4, "arousal": 0.7,  "category": "negative",  "color": "#a88e7e"},
    "optimism":       {"valence": 0.7,  "arousal": 0.4,  "category": "positive",  "color": "#9ebc7e"},
    "pride":          {"valence": 0.8,  "arousal": 0.5,  "category": "positive",  "color": "#bcb06b"},
    "realisation":    {"valence": 0.2,  "arousal": 0.4,  "category": "ambiguous", "color": "#a8a87e"},
    "relief":         {"valence": 0.6,  "arousal": -0.3, "category": "positive",  "color": "#7ebca8"},
    "remorse":        {"valence": -0.7, "arousal": -0.1, "category": "negative",  "color": "#8e7090"},
    "sadness":        {"valence": -0.8, "arousal": -0.5, "category": "negative",  "color": "#7070a8"},
    "surprise":       {"valence": 0.3,  "arousal": 0.8,  "category": "ambiguous", "color": "#d4c46e"},
    "neutral":        {"valence": 0.0,  "arousal": 0.0,  "category": "neutral",   "color": "#888880"},
}

ALL_EMOTION_LABELS = list(GOEMOTIONS.keys())


# ══════════════════════════════════
#  CLASSIFICATION
# ══════════════════════════════════

async def classify_emotion(api_key: str, text: str) -> Dict:
    """
    Classify text emotion using GPT-4o-mini with all 28 GoEmotions
    labels enumerated explicitly to prevent hallucination.
    Returns {emotion, intensity, reasoning, valence, arousal, color, category}.
    Falls back to 'neutral' on any error.
    """
    labels_str = ", ".join(ALL_EMOTION_LABELS)

    prompt = f"""Classify the dominant emotion in this text using EXACTLY one of these 28 GoEmotions labels:
{labels_str}

Text: "{text[:1000]}"

Respond with ONLY valid JSON, no markdown:
{{"emotion": "one_of_the_28_labels", "intensity": 0.7, "reasoning": "Brief explanation"}}

Rules:
- emotion MUST be exactly one of the 28 labels listed above
- intensity is a float from 0.0 to 1.0
- If unsure, use "neutral"
"""

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 100,
                },
            )

        if resp.status_code != 200:
            raise Exception(f"API error: {resp.status_code}")

        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)

        emotion = result.get("emotion", "neutral")
        if emotion not in GOEMOTIONS:
            emotion = "neutral"

        emo_data = GOEMOTIONS[emotion]
        return {
            "emotion": emotion,
            "intensity": min(1.0, max(0.0, float(result.get("intensity", 0.5)))),
            "reasoning": result.get("reasoning", ""),
            "valence": emo_data["valence"],
            "arousal": emo_data["arousal"],
            "color": emo_data["color"],
            "category": emo_data["category"],
        }

    except Exception:
        emo_data = GOEMOTIONS["neutral"]
        return {
            "emotion": "neutral",
            "intensity": 0.3,
            "reasoning": "Classification failed — defaulting to neutral",
            "valence": emo_data["valence"],
            "arousal": emo_data["arousal"],
            "color": emo_data["color"],
            "category": emo_data["category"],
        }


# ══════════════════════════════════
#  TEXT COLLECTION
# ══════════════════════════════════

CHATS_DIR = Path(__file__).parent / "chats"
CONVOS_DIR = Path(__file__).parent / "conversations"


def collect_recent_text(days: int = 7) -> List[Dict]:
    """
    Collect user-authored text from the last N days.
    Sources: /chats/ (user messages only) and /conversations/ (user turns only).
    """
    texts = []
    today = date.today()

    for d in range(days):
        day = today - timedelta(days=d)
        day_str = day.isoformat()

        # Chat messages
        chat_path = CHATS_DIR / f"chat_{day_str}.json"
        if chat_path.exists():
            try:
                chat = json.loads(chat_path.read_text())
                for msg in chat.get("messages", []):
                    if msg.get("role") == "user":
                        texts.append({
                            "text": msg["content"],
                            "date": day_str,
                            "source": "chat",
                            "timestamp": msg.get("timestamp", ""),
                        })
            except Exception:
                pass

        # Morning call conversations
        convo_path = CONVOS_DIR / f"morning_call_{day_str}.json"
        if convo_path.exists():
            try:
                convo = json.loads(convo_path.read_text())
                for turn in convo.get("turns", []):
                    if turn.get("role") == "user":
                        texts.append({
                            "text": turn["text"],
                            "date": day_str,
                            "source": "morning_call",
                            "timestamp": turn.get("timestamp", ""),
                        })
            except Exception:
                pass

    return texts


# ══════════════════════════════════
#  PATTERN DETECTION
# ══════════════════════════════════

async def extract_topics(api_key: str, texts: List[Dict]) -> List[Dict]:
    """
    Find recurring topics by MEANING (not keyword matching).
    Returns list of {topic, count, examples}, max 6.
    """
    combined = "\n".join([
        f"[{t['date']}] {t['text'][:200]}" for t in texts[:50]
    ])

    if len(combined) < 50:
        return []

    prompt = f"""Analyze these messages from the last week and find recurring TOPICS — themes that come up multiple times, by meaning not exact words.

Messages:
{combined[:5000]}

Return ONLY valid JSON (no markdown):
[
  {{"topic": "Descriptive topic name", "count": 3, "examples": ["brief quote 1", "brief quote 2"]}},
  ...
]

Rules:
- Maximum 6 topics
- Count = how many separate messages touch this topic
- Examples = 1-2 short excerpts (under 15 words each)
- Group by meaning, not keywords
- Ignore trivial topics (greetings, logistics)
"""

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 400,
                },
            )

        if resp.status_code != 200:
            return []

        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)[:6]

    except Exception:
        return []


async def detect_unresolved_loops(api_key: str, texts: List[Dict]) -> List[str]:
    """
    Find statements like "I need to / I should / I'll / planning to"
    that have no subsequent resolution in the conversation history.
    Returns top 3 unresolved loops as strings.
    """
    combined = "\n".join([
        f"[{t['date']}] {t['text'][:200]}" for t in texts[:50]
    ])

    if len(combined) < 50:
        return []

    prompt = f"""Analyze these messages and find UNRESOLVED LOOPS — things the person said they need to do, should do, want to do, or plan to do, but there's no evidence they actually did it.

Look for patterns like:
- "I need to talk to..."
- "I should probably..."
- "I'll do it tomorrow"
- "Planning to..."
- "I haven't gotten around to..."

Messages:
{combined[:5000]}

Return ONLY valid JSON (no markdown):
["Unresolved loop 1 — brief description", "Loop 2", "Loop 3"]

Maximum 3 loops. Be specific — include names, topics, and timeframes mentioned.
If no unresolved loops found, return [].
"""

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 200,
                },
            )

        if resp.status_code != 200:
            return []

        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)[:3]

    except Exception:
        return []


# ══════════════════════════════════
#  PROACTIVE SYNTHESIS
#  The ONE-INSIGHT RULE
# ══════════════════════════════════

async def generate_weekly_pattern(api_key: str) -> Optional[Dict]:
    """
    Full proactive pipeline:
    1. Collect recent text (7 days)
    2. Classify emotions for each
    3. Find dominant emotion
    4. Extract recurring topics
    5. Detect unresolved loops
    6. Generate ONE insight message

    Returns {message, dominant_emotion, emotion_color, top_topics, open_loops}
    or None if insufficient data.
    """
    texts = collect_recent_text(days=7)

    if len(texts) < 3:
        return None

    # 1. Classify emotions (sample up to 15 for cost efficiency)
    sample = texts[:15]
    emotions = []
    for t in sample:
        result = await classify_emotion(api_key, t["text"])
        emotions.append(result)

    # 2. Find dominant emotion (most frequent non-neutral)
    emotion_counts: Dict[str, int] = {}
    for e in emotions:
        emo = e["emotion"]
        if emo != "neutral":
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1

    if emotion_counts:
        dominant = max(emotion_counts, key=emotion_counts.get)
    else:
        dominant = "neutral"

    dominant_data = GOEMOTIONS.get(dominant, GOEMOTIONS["neutral"])

    # 3. Extract topics
    topics = await extract_topics(api_key, texts)
    topic_names = [t["topic"] for t in topics[:4]]

    # 4. Detect unresolved loops
    loops = await detect_unresolved_loops(api_key, texts)

    # 5. ONE synthesis message
    context = f"""
Dominant emotion this week: {dominant} (intensity across messages)
Topics mentioned repeatedly: {', '.join(topic_names) if topic_names else 'varied'}
Unresolved loops: {'; '.join(loops) if loops else 'none detected'}
Sample messages: {'; '.join([t['text'][:100] for t in texts[:5]])}
"""

    synthesis_prompt = f"""You are Thine — a deeply perceptive AI co-founder who has been observing this founder's week.

Here's what you noticed:
{context}

Generate a SINGLE proactive message to greet them this morning.

RULES:
- This is not a summary. It's a single insight — one thing you noticed that they might not have seen themselves.
- End with a single open question.
- Maximum 3 sentences total.
- Start with "I noticed something." or "Something caught my attention."
- Never list things. Never use bullet points.
- One flowing observation that makes them feel seen.
- Be specific — use their actual words, topics, and patterns.
"""

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": synthesis_prompt}],
                    "temperature": 0.75,
                    "max_tokens": 200,
                },
            )

        if resp.status_code != 200:
            return None

        message = resp.json()["choices"][0]["message"]["content"].strip()

        return {
            "message": message,
            "dominant_emotion": dominant,
            "emotion_color": dominant_data["color"],
            "emotion_category": dominant_data["category"],
            "top_topics": topic_names,
            "open_loops": loops,
        }

    except Exception:
        return None


# ══════════════════════════════════
#  STORY BUILDER
# ══════════════════════════════════

MEMORY_DIR_PATH = Path(__file__).parent / "memory_store"


def _group_texts_by_week(texts: List[Dict]) -> Dict[str, List[Dict]]:
    """Group texts by ISO week start (Monday)."""
    weeks: Dict[str, List[Dict]] = {}
    for t in texts:
        try:
            d = datetime.fromisoformat(t["date"]) if "T" in t["date"] else datetime.strptime(t["date"], "%Y-%m-%d")
            # Get Monday of that week
            monday = d - timedelta(days=d.weekday())
            week_label = monday.strftime("%Y-%m-%d")
            if week_label not in weeks:
                weeks[week_label] = []
            weeks[week_label].append(t)
        except Exception:
            continue
    return weeks


async def build_weekly_arc_entry(api_key: str, week_texts: List[Dict],
                                 week_label: str) -> Optional[Dict]:
    """
    Build a single week's arc entry for the Story timeline.
    Returns {week_label, dominant_emotion, emotion_color, emotion_category,
             top_topics, key_decision, verbatim_quote, message_count}.
    """
    if len(week_texts) < 2:
        return None

    combined = "\n".join([
        f"[{t['date']}] {t['text'][:200]}" for t in week_texts[:30]
    ])

    prompt = f"""You are analyzing one week of a founder's messages for their longitudinal story.

Week of {week_label}:
{combined[:5000]}

Return ONLY valid JSON (no markdown):
{{
  "dominant_emotion": "one of: admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realisation, relief, remorse, sadness, surprise, neutral",
  "top_topics": ["topic1", "topic2", "topic3"],
  "key_decision": "The most significant decision or realization this week, in one sentence. If none, say 'No major decisions.'",
  "verbatim_quote": "Copy one sentence verbatim from the messages above that best captures the emotional truth of this week. Must be an exact quote."
}}

Rules:
- dominant_emotion MUST be from the list above
- top_topics: max 3, descriptive names
- verbatim_quote: EXACT copy from the messages, not paraphrased
"""

    try:
        async with httpx.AsyncClient(timeout=25) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 300,
                },
            )

        if resp.status_code != 200:
            return None

        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)

        emotion = result.get("dominant_emotion", "neutral")
        if emotion not in GOEMOTIONS:
            emotion = "neutral"

        emo_data = GOEMOTIONS[emotion]

        return {
            "week_label": week_label,
            "dominant_emotion": emotion,
            "emotion_color": emo_data["color"],
            "emotion_category": emo_data["category"],
            "top_topics": result.get("top_topics", [])[:3],
            "key_decision": result.get("key_decision", ""),
            "verbatim_quote": result.get("verbatim_quote", ""),
            "message_count": len(week_texts),
        }

    except Exception:
        return None


async def build_full_story(api_key: str, weeks_back: int = 12) -> List[Dict]:
    """
    Build the complete Story timeline.
    Groups all recent text by ISO week, builds arc entries for each,
    returns ordered list newest-first.
    """
    # Collect text from all available days
    texts = collect_recent_text(days=weeks_back * 7)

    if not texts:
        return []

    weeks = _group_texts_by_week(texts)
    story = []

    # Sort weeks newest-first
    sorted_weeks = sorted(weeks.keys(), reverse=True)

    for week_label in sorted_weeks:
        week_texts = weeks[week_label]
        entry = await build_weekly_arc_entry(api_key, week_texts, week_label)
        if entry:
            story.append(entry)

    return story
