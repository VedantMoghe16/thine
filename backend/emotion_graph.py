"""
Relationship Emotion Graph for Thine.
Uses GoEmotions taxonomy (28 emotions) to analyse text about people.
Maps each person onto a 2D valence-arousal emotion space.
Pulls from Gmail threads + dummy data when not connected.
"""

import json
import httpx
import asyncio
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from datetime import datetime, date, timedelta
import random

router = APIRouter(prefix="/api/emotions", tags=["Emotion Graph"])

# ══════════════════════════════════
#  GoEmotions Taxonomy
#  27 emotions + neutral mapped to Valence (positive/negative) + Arousal (calm/excited)
# ══════════════════════════════════

GOEMOTIONS_MAP = {
    # (valence: -1 to 1, arousal: -1 to 1)
    "admiration":    {"v": 0.8,  "a": 0.3,  "color": "#6b9e78", "category": "positive"},
    "amusement":     {"v": 0.9,  "a": 0.5,  "color": "#8fbc8f", "category": "positive"},
    "anger":         {"v": -0.9, "a": 0.9,  "color": "#c47070", "category": "negative"},
    "annoyance":     {"v": -0.5, "a": 0.4,  "color": "#d4916e", "category": "negative"},
    "approval":      {"v": 0.7,  "a": 0.2,  "color": "#7eb8a4", "category": "positive"},
    "caring":        {"v": 0.8,  "a": 0.1,  "color": "#79b8a0", "category": "positive"},
    "confusion":     {"v": -0.2, "a": 0.3,  "color": "#b8a87e", "category": "ambiguous"},
    "curiosity":     {"v": 0.5,  "a": 0.6,  "color": "#8fb8d4", "category": "positive"},
    "desire":        {"v": 0.6,  "a": 0.7,  "color": "#c9a96e", "category": "positive"},
    "disappointment":{"v": -0.7, "a": -0.3, "color": "#9e7e7e", "category": "negative"},
    "disapproval":   {"v": -0.7, "a": 0.2,  "color": "#c47070", "category": "negative"},
    "disgust":       {"v": -0.9, "a": 0.5,  "color": "#a87e7e", "category": "negative"},
    "embarrassment": {"v": -0.4, "a": 0.2,  "color": "#c49e7e", "category": "negative"},
    "excitement":    {"v": 0.9,  "a": 0.9,  "color": "#c9a96e", "category": "positive"},
    "fear":          {"v": -0.8, "a": 0.8,  "color": "#a87ea8", "category": "negative"},
    "gratitude":     {"v": 0.9,  "a": 0.2,  "color": "#6b9e78", "category": "positive"},
    "grief":         {"v": -0.9, "a": -0.4, "color": "#7e7ea8", "category": "negative"},
    "joy":           {"v": 0.95, "a": 0.7,  "color": "#8fbc6b", "category": "positive"},
    "love":          {"v": 0.95, "a": 0.4,  "color": "#c96e8f", "category": "positive"},
    "nervousness":   {"v": -0.4, "a": 0.7,  "color": "#c4a470", "category": "negative"},
    "optimism":      {"v": 0.8,  "a": 0.5,  "color": "#8fb86b", "category": "positive"},
    "pride":         {"v": 0.8,  "a": 0.6,  "color": "#8f8fbc", "category": "positive"},
    "realisation":   {"v": 0.2,  "a": 0.4,  "color": "#8fb8d4", "category": "ambiguous"},
    "relief":        {"v": 0.7,  "a": -0.4, "color": "#7ea87e", "category": "positive"},
    "remorse":       {"v": -0.7, "a": -0.1, "color": "#9e7e9e", "category": "negative"},
    "sadness":       {"v": -0.8, "a": -0.5, "color": "#7e7ea8", "category": "negative"},
    "surprise":      {"v": 0.3,  "a": 0.8,  "color": "#d4c46e", "category": "ambiguous"},
    "neutral":       {"v": 0.0,  "a": 0.0,  "color": "#888880", "category": "neutral"},
}


# ══════════════════════════════════
#  DUMMY DATA (for demo without Gmail)
# ══════════════════════════════════

DUMMY_RELATIONSHIPS = [
    {
        "name": "Arjun",
        "role": "Co-founder",
        "messages": [
            "Had a really productive session with Arjun today. We finally aligned on the product vision after weeks of going back and forth. Feeling hopeful.",
            "Arjun pushed back hard on the timeline again. I get it but it's exhausting having to justify every decision.",
            "Great energy from Arjun in the team standup. He's carrying a lot and doing it quietly.",
            "Arjun sent a late-night message second-guessing the investor pitch. Felt anxious reading it.",
            "Lunch with Arjun. He said something that's been staying with me — 'we're building something that matters'. I needed that today.",
        ]
    },
    {
        "name": "Priya",
        "role": "Investor",
        "messages": [
            "Priya gave us really tough feedback on the deck. Hard to hear but probably right.",
            "She cancelled the monthly check-in again. Third time this quarter. Starting to wonder.",
            "Priya introduced us to three warm leads out of nowhere. Surprised and grateful.",
            "Her email was short. Two lines. I couldn't tell if she's losing confidence or just busy.",
            "She asked pointed questions about burn rate. The tone felt different from before.",
        ]
    },
    {
        "name": "Rahul",
        "role": "Lead Engineer",
        "messages": [
            "Rahul shipped the entire auth module in 2 days. I don't say this enough — he's exceptional.",
            "He seems quiet lately. I asked if something was wrong, he said no. I'm not sure I believe him.",
            "Rahul flagged a major technical debt issue I'd been ignoring. I'm glad he did but also embarrassed I missed it.",
            "Great conversation about architecture today. His thinking is always ten steps ahead.",
            "He mentioned he got a recruiter message. Casually. I don't think it was casual.",
        ]
    },
    {
        "name": "Meera",
        "role": "Mentor",
        "messages": [
            "Called Meera after the bad week. She has this way of making everything feel navigable.",
            "She asked me what I was afraid of. I couldn't answer. That's probably the point.",
            "Meera introduced me to her network without being asked. That means a lot.",
            "She was direct today in a way that stung. She said I'm making decisions from fear, not conviction.",
            "Every call with Meera makes me feel like I know less but care more. I think that's good.",
        ]
    },
    {
        "name": "Karan",
        "role": "Advisor",
        "messages": [
            "Karan showed up 20 minutes late to the advisory session. Again.",
            "He had some surface-level advice that felt like he hadn't read the brief.",
            "To be fair, his connection to the enterprise space is genuinely valuable.",
            "Felt a bit like I was performing for him rather than being helped.",
            "He means well. I think. The relationship just feels more transactional than I expected.",
        ]
    },
]


# ══════════════════════════════════
#  OPENAI EMOTION ANALYSIS
# ══════════════════════════════════

async def analyse_emotions_with_gpt(
    api_key: str,
    name: str,
    role: str,
    messages: List[str]
) -> Dict[str, Any]:
    """Use GPT-4o to classify emotions per message using GoEmotions taxonomy."""

    emotions_list = list(GOEMOTIONS_MAP.keys())
    combined_text = "\n".join([f"- {m}" for m in messages])

    prompt = f"""You are an emotion analyst using the GoEmotions taxonomy.
Analyse the following messages a founder wrote about a person named {name} ({role}).

Messages:
{combined_text}

Available emotions (GoEmotions taxonomy):
{', '.join(emotions_list)}

For each message, identify the PRIMARY emotion the founder feels toward or because of this person.
Then compute the OVERALL relationship emotion profile.

Respond ONLY in valid JSON (no markdown):
{{
  "per_message_emotions": [
    {{"message_idx": 0, "emotion": "one of the 28 emotions", "intensity": 0.0-1.0, "reasoning": "1 sentence"}},
    ...
  ],
  "dominant_emotions": ["top 3 emotions overall in order"],
  "overall_valence": -1.0 to 1.0,
  "overall_arousal": -1.0 to 1.0,
  "relationship_health": "thriving|stable|strained|complicated|concerning",
  "trend": "improving|stable|declining|volatile",
  "insight": "2-3 sentences of real insight about this relationship pattern. What does the emotional trajectory reveal?",
  "what_this_person_brings": "1 sentence — what energy or value this person adds to the founder's life",
  "red_flag": "1 sentence if there's a concern — or null if none",
  "suggested_action": "1 concrete action for this relationship this week"
}}"""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 1200
            }
        )

    if resp.status_code != 200:
        raise HTTPException(400, "Emotion analysis failed")

    raw = resp.json()["choices"][0]["message"]["content"].strip()
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    result = json.loads(cleaned)

    # Enrich with 2D coordinates from GoEmotions map
    dominant = result.get("dominant_emotions", ["neutral"])
    primary_emotion = dominant[0] if dominant else "neutral"
    emotion_data = GOEMOTIONS_MAP.get(primary_emotion, GOEMOTIONS_MAP["neutral"])

    result["primary_emotion"] = primary_emotion
    result["emotion_color"] = emotion_data["color"]
    result["plot_x"] = result.get("overall_valence", emotion_data["v"])
    result["plot_y"] = result.get("overall_arousal", emotion_data["a"])
    result["name"] = name
    result["role"] = role

    return result


async def generate_graph_summary(api_key: str, people_analyses: List[Dict]) -> Dict[str, Any]:
    """Generate an overall relationship landscape summary."""
    summary_data = json.dumps([{
        "name": p["name"],
        "role": p["role"],
        "dominant_emotions": p.get("dominant_emotions", []),
        "relationship_health": p.get("relationship_health"),
        "trend": p.get("trend"),
        "insight": p.get("insight"),
    } for p in people_analyses], indent=2)

    prompt = f"""You are Thine, analysing a founder's full relationship landscape based on their emotional patterns.

Relationship data:
{summary_data}

Respond ONLY in valid JSON (no markdown):
{{
  "landscape_headline": "1 sentence that captures the emotional state of this founder's relationships right now",
  "energy_balance": "Are they net-gaining or net-losing energy from their relationships? Be specific.",
  "most_important_relationship": "Name and why — the relationship with the most leverage on their trajectory right now",
  "most_concerning_relationship": "Name and why — or null if none",
  "missing_relationship": "What kind of person or relationship is notably absent from this map?",
  "pattern": "The one emotional pattern that shows up across multiple relationships",
  "week_recommendation": "2-3 sentences: what should they do in their relationships this week, specifically?"
}}"""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.6,
                "max_tokens": 600
            }
        )

    raw = resp.json()["choices"][0]["message"]["content"].strip()
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(cleaned)


# ══════════════════════════════════
#  GMAIL EMOTION EXTRACTION
# ══════════════════════════════════

def extract_gmail_relationships(emails: List[Dict]) -> Dict[str, List[str]]:
    """Group Gmail messages by sender and extract text for emotion analysis."""
    from collections import defaultdict
    grouped = defaultdict(list)

    for email in emails:
        sender = email.get("from", "Unknown")
        # Clean up sender name
        if "<" in sender:
            name = sender.split("<")[0].strip().strip('"')
        else:
            name = sender.split("@")[0] if "@" in sender else sender

        snippet = email.get("snippet", "")
        subject = email.get("subject", "")
        if snippet or subject:
            grouped[name].append(f"Email: {subject}. {snippet}")

    return dict(grouped)


# ══════════════════════════════════
#  API ROUTES
# ══════════════════════════════════

class AnalyseRelationshipsRequest(BaseModel):
    api_key: str
    use_dummy_data: Optional[bool] = True
    custom_relationships: Optional[List[Dict]] = None  # [{name, role, messages: []}]


@router.post("/analyse")
async def analyse_relationships(req: AnalyseRelationshipsRequest):
    """Run full GoEmotions analysis on all relationships."""

    # Determine data source
    if req.custom_relationships:
        relationships = req.custom_relationships
    elif req.use_dummy_data:
        relationships = DUMMY_RELATIONSHIPS
    else:
        # Try to pull from Gmail
        try:
            from google_auth import get_valid_credentials
            from integrations import fetch_gmail_summary
            creds = get_valid_credentials()
            if creds:
                emails = fetch_gmail_summary()
                grouped = extract_gmail_relationships(emails)
                relationships = [
                    {"name": name, "role": "Contact", "messages": msgs}
                    for name, msgs in grouped.items()
                    if len(msgs) >= 2
                ][:8]  # Analyse top 8
            else:
                relationships = DUMMY_RELATIONSHIPS
        except Exception:
            relationships = DUMMY_RELATIONSHIPS

    # Analyse each person in parallel
    tasks = [
        analyse_emotions_with_gpt(
            req.api_key,
            r["name"],
            r.get("role", "Contact"),
            r["messages"]
        )
        for r in relationships
    ]

    people_analyses = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out errors
    valid_analyses = [a for a in people_analyses if isinstance(a, dict)]

    if not valid_analyses:
        raise HTTPException(500, "All analyses failed")

    # Generate overall summary
    summary = await generate_graph_summary(req.api_key, valid_analyses)

    return {
        "people": valid_analyses,
        "summary": summary,
        "emotion_map": GOEMOTIONS_MAP,
        "data_source": "custom" if req.custom_relationships else ("dummy" if req.use_dummy_data else "gmail"),
        "analysed_at": datetime.now().isoformat(),
    }


@router.get("/emotions-reference")
async def get_emotions_reference():
    """Return the full GoEmotions taxonomy with coordinates."""
    return GOEMOTIONS_MAP


class AnalyzeLandscapeRequest(BaseModel):
    people: List[str]

@router.post("/landscape/momentum")
async def get_landscape_momentum(req: AnalyzeLandscapeRequest):
    """
    Returns the dynamic momentum for all requested relationships.
    Used by the frontend to draw the Comet/Arrow graphs and pop-ups.
    """
    landscape = []
    
    # Richer demo states to populate the interactive UI popups
    demo_states = {
        "Arjun": {
            "base_v": 0.8, "base_a": 0.5, "curr_v": -0.6, "curr_a": 0.8, "anomaly": True,
            "summary": "Co-founder misalignment regarding the product roadmap.",
            "changed": "Shifted from collaborative excitement to high-tension frustration due to constant timeline pushbacks.",
            "action": "Schedule a 2-hour strategic alignment session. Stop debating timelines and start debating the underlying vision."
        },
        "Priya": {
            "base_v": 0.6, "base_a": 0.2, "curr_v": 0.5, "curr_a": 0.3, "anomaly": False,
            "summary": "Lead investor evaluating Series A.",
            "changed": "Slight cooling in warmth after recent deck feedback, but remains stable overall.",
            "action": "Incorporate her feedback on the burn rate before the next check-in to show you listen."
        },
        "Rahul": {
            "base_v": 0.7, "base_a": -0.2, "curr_v": 0.4, "curr_a": 0.5, "anomaly": False,
            "summary": "Lead Engineer showing signs of flight risk.",
            "changed": "Valence is dropping while arousal (tension/stress) is rising due to firefighting mode.",
            "action": "Carve out 20% of his time this week for pure, uninterrupted architecture work."
        },
        "Meera": {
            "base_v": 0.9, "base_a": 0.1, "curr_v": 0.8, "curr_a": 0.2, "anomaly": False,
            "summary": "High-value mentor relationship.",
            "changed": "Maintains high positive valence. Recent tough feedback caused a slight, healthy spike in arousal.",
            "action": "Send a short note thanking her for the direct feedback on your 'fear-based' decisions."
        },
        "Karan": {
            "base_v": 0.2, "base_a": 0.0, "curr_v": -0.2, "curr_a": -0.1, "anomaly": False,
            "summary": "Advisory relationship feeling transactional.",
            "changed": "Drifted from neutral into mild disappointment following late appearances.",
            "action": "Evaluate if his enterprise network is worth the cognitive drain. Consider winding down."
        },
    }

    anomalies = []

    for person in req.people:
        state = demo_states.get(person, {
            "base_v": 0, "base_a": 0, "curr_v": 0, "curr_a": 0, "anomaly": False,
            "summary": "Insufficient data.", "changed": "N/A", "action": "N/A"
        })
        
        vector_x = round(state["curr_v"] - state["base_v"], 3)
        vector_y = round(state["curr_a"] - state["base_a"], 3)
        
        velocity_data = {
            "name": person,
            "baseline_x": state["base_v"],
            "baseline_y": state["base_a"],
            "current_x": state["curr_v"],
            "current_y": state["curr_a"],
            "vector_x": vector_x,
            "vector_y": vector_y,
            "is_anomaly": state["anomaly"],
            "summary": state["summary"],
            "changed": state["changed"],
            "action": state["action"]
        }
        landscape.append(velocity_data)
        
        if state["anomaly"]:
            anomalies.append(velocity_data)

    insight = None
    if anomalies:
        names = [a["name"] for a in anomalies]
        insight = (f"I'm looking at your relationship velocity. Your interactions with {', '.join(names)} "
                   f"have diverged sharply from their 30-day baseline. The data shows a massive drop in patience. "
                   f"Don't write them off as 'having a bad week'—this is a systemic shift.")

    return {
        "landscape": landscape,
        "anomalies_detected": len(anomalies),
        "thine_insight": insight
    }