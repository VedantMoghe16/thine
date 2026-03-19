"""
Memory Service for Thine — The RAG Pipeline.

Data flow: Import → Parse → Chunk (sliding window) → Summarize (GPT-4o-mini)
→ Embed (text-embedding-3-small) → Store (flat JSON) → Retrieve (cosine similarity)
→ Inject into chat system prompt.

Why sliding window (overlap=5): Conversations don't have hard boundaries.
A 5-message overlap (~1 topic transition) ensures no thread is split mid-thought.

Why GPT-4o-mini: 15× cheaper than GPT-4o, sufficient for summarization tasks.
GPT-4o is reserved for user-facing reasoning where quality matters most.

Why flat JSON + cosine similarity: Under 10,000 memories, pure Python math
takes <50ms. No Pinecone, no Weaviate, no infra dependency. Works offline.
"""

import json
import re
import io
import zipfile
import math
import httpx
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Any

# ══════════════════════════════════
#  STORAGE
# ══════════════════════════════════

MEMORY_DIR = Path(__file__).parent / "memory_store"
MEMORY_DIR.mkdir(exist_ok=True)
MEMORY_FILE = MEMORY_DIR / "memories.json"
ONBOARDING_FILE = MEMORY_DIR / "onboarding_status.json"

MAX_MEMORIES = 5000  # Cap — newest wins


def load_memories() -> List[Dict]:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())
    return []


def save_memories(memories: List[Dict]):
    # Cap at MAX_MEMORIES — newest entries survive
    if len(memories) > MAX_MEMORIES:
        memories = memories[-MAX_MEMORIES:]
    MEMORY_FILE.write_text(json.dumps(memories, indent=2))


def add_memory(summary: str, raw_text: str, source: str,
               embedding: List[float], metadata: Optional[Dict] = None):
    """Append a single memory entry to the store."""
    memories = load_memories()
    entry = {
        "summary": summary,
        "raw_text": raw_text[:2000],  # Keep raw text manageable
        "source": source,
        "embedding": embedding,
        "metadata": metadata or {},
        "created_at": datetime.now().isoformat(),
    }
    memories.append(entry)
    save_memories(memories)


# ══════════════════════════════════
#  PARSERS
# ══════════════════════════════════

# System messages to filter out
SYSTEM_FILTERS = [
    "end-to-end encrypted",
    "<media omitted>",
    "media omitted",
    "messages and calls are end-to-end encrypted",
    "you created group",
    "added you",
    "changed the subject",
    "changed this group",
    "left",
    "removed",
    "null",
]


def _is_system_message(text: str) -> bool:
    lower = text.lower().strip()
    return any(f in lower for f in SYSTEM_FILTERS) or len(lower) < 2


def parse_whatsapp(raw_text: str) -> list:
    """
    Enterprise-grade WhatsApp parser.
    Handles iOS (brackets), Android (dashes), 12hr/24hr, and multiline messages.
    """
    # This regex handles almost every global WhatsApp date/time format
    pattern = re.compile(
        r'^(?:\[)?(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}[, ]+\d{1,2}:\d{2}(?::\d{2})?(?:[ \u202f]?[APap][mM])?)(?:\])?\s*[-:]?\s*([^:]+):\s*(.+)$'
    )
    
    messages = []
    lines = raw_text.split('\n')
    
    for line in lines:
        line = line.strip()
        if not line: 
            continue
            
        match = pattern.match(line)
        if match:
            timestamp, sender, text = match.groups()
            
            # Skip WhatsApp auto-generated system messages
            if "end-to-end encrypted" in text or "omitted" in text or "image omitted" in text:
                continue
                
            messages.append({
                "timestamp": timestamp.strip(),
                "sender": sender.strip(),
                "text": text.strip()
            })
        elif messages:
            # If the line doesn't start with a timestamp, it's a continuation of the previous message
            messages[-1]["text"] += f" {line}"
            
    return messages


def parse_slack_zip(zip_bytes: bytes) -> List[Dict]:
    """
    Parse Slack export .zip file.
    Reads per-channel per-day JSON files, resolves user IDs to display names
    via users.json if present, skips channels.json and integration_logs.json.
    """
    messages = []
    user_map = {}

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        # Build user ID → display name map from users.json if it exists
        for name in zf.namelist():
            if name.endswith("users.json"):
                try:
                    users = json.loads(zf.read(name))
                    for u in users:
                        uid = u.get("id", "")
                        display = (u.get("profile", {}).get("display_name")
                                   or u.get("real_name")
                                   or u.get("name", uid))
                        user_map[uid] = display
                except Exception:
                    pass

        # Parse channel message files
        for name in zf.namelist():
            # Skip meta files
            if any(skip in name for skip in [
                "channels.json", "integration_logs", "users.json",
                "__MACOSX", ".DS_Store"
            ]):
                continue

            # Only process JSON files inside channel folders
            if not name.endswith(".json"):
                continue

            try:
                data = json.loads(zf.read(name))
                if not isinstance(data, list):
                    continue

                # Extract channel name from path (channel_name/date.json)
                parts = name.split("/")
                channel = parts[-2] if len(parts) >= 2 else "unknown"

                for msg in data:
                    if msg.get("subtype"):
                        continue  # Skip system messages
                    text = msg.get("text", "").strip()
                    if not text or len(text) < 3:
                        continue

                    user_id = msg.get("user", "unknown")
                    sender = user_map.get(user_id, user_id)
                    ts = msg.get("ts", "")

                    try:
                        dt = datetime.fromtimestamp(float(ts))
                        date_str = dt.strftime("%Y-%m-%d")
                        time_str = dt.strftime("%H:%M")
                    except Exception:
                        date_str = "unknown"
                        time_str = "unknown"

                    messages.append({
                        "date": date_str,
                        "time": time_str,
                        "sender": sender,
                        "text": text,
                        "channel": channel,
                    })
            except Exception:
                continue

    return messages


# ══════════════════════════════════
#  CHUNKER
# ══════════════════════════════════

def chunk_messages(messages: List[Dict], chunk_size: int = 20,
                   overlap: int = 5) -> List[str]:
    """
    Sliding window chunker.

    Why overlap=5: Conversations don't have hard topic boundaries.
    A 5-message overlap ensures ~1 topic transition is captured in both
    adjacent chunks, so no thread gets split mid-thought. 5 is roughly
    the number of messages in a single conversational exchange (claim,
    response, follow-up, clarification, conclusion).
    """
    if not messages:
        return []

    # Format each message as [DATE TIME] SENDER: TEXT
    formatted = []
    for m in messages:
        date = m.get("date", "")
        time = m.get("time", "")
        sender = m.get("sender", "unknown")
        text = m.get("text", "")
        formatted.append(f"[{date} {time}] {sender}: {text}")

    chunks = []
    step = max(1, chunk_size - overlap)

    for i in range(0, len(formatted), step):
        chunk = formatted[i:i + chunk_size]
        chunk_text = "\n".join(chunk)
        chunks.append(chunk_text)

        # If this chunk captured everything remaining, stop
        if i + chunk_size >= len(formatted):
            break

    return chunks


# ══════════════════════════════════
#  INGESTION PIPELINE
# ══════════════════════════════════

async def summarize_chunk(api_key: str, text: str, source: str) -> str:
    """
    Summarize a chunk of conversation using GPT-4o-mini.
    Prompt asks for WHO, WHAT, DECISIONS, tensions, emotional texture.
    """
    prompt = f"""Summarize this conversation excerpt from {source}.

Your summary must capture:
- WHO was involved (use actual names)
- WHAT was discussed or felt
- Any DECISIONS made
- Any tensions, disagreements, or significant emotional moments
- Key dates or deadlines mentioned

Be specific and concrete. Preserve names, dates, and emotional texture.
Do not generalize. Max 3 sentences.

---
{text[:6000]}
---

Summary:"""

    async with httpx.AsyncClient(timeout=30) as client:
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
                "max_tokens": 200,
            },
        )

    if resp.status_code != 200:
        return text[:200]  # Fallback to raw truncation

    return resp.json()["choices"][0]["message"]["content"].strip()


async def embed_text(api_key: str, text: str) -> List[float]:
    """
    Generate embedding using text-embedding-3-small (1536 dimensions).
    Input capped at 8000 chars to stay within token limits.
    """
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "text-embedding-3-small",
                "input": text[:8000],
            },
        )

    if resp.status_code != 200:
        return []

    return resp.json()["data"][0]["embedding"]


async def ingest_chunks(api_key: str, chunks: List[str], source: str,
                        metadata: Optional[Dict] = None) -> int:
    """
    Full ingestion pipeline: summarize → embed → store.
    Returns count of memories stored. Skips chunks under 50 chars.
    """
    stored = 0
    meta = metadata or {}

    for chunk in chunks:
        if len(chunk.strip()) < 50:
            continue

        summary = await summarize_chunk(api_key, chunk, source)
        embedding = await embed_text(api_key, summary)

        if not embedding:
            # Store without embedding — will work via recency fallback
            embedding = []

        add_memory(
            summary=summary,
            raw_text=chunk,
            source=source,
            embedding=embedding,
            metadata=meta,
        )
        stored += 1

    return stored


# ══════════════════════════════════
#  RETRIEVAL
# ══════════════════════════════════

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """
    Pure Python cosine similarity. No numpy needed.
    For <10,000 memories with 1536-dim vectors, this is <50ms.
    """
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


async def retrieve_relevant_memories(api_key: str, query: str,
                                     top_k: int = 6) -> str:
    """
    Embed the query, score all memories by cosine similarity,
    return top_k formatted as a [LONG-TERM MEMORY] block for
    system prompt injection.

    Fallback: if embedding fails, return most recent memories.
    """
    memories = load_memories()
    if not memories:
        return ""

    query_embedding = await embed_text(api_key, query)

    if query_embedding:
        # Score all memories with embeddings
        scored = []
        for m in memories:
            if m.get("embedding"):
                score = cosine_similarity(query_embedding, m["embedding"])
                scored.append((score, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [m for _, m in scored[:top_k]]
    else:
        # Fallback: most recent memories
        top = memories[-top_k:]

    if not top:
        return ""

    lines = ["[LONG-TERM MEMORY — Thine remembers these from past conversations]"]
    for m in top:
        source = m.get("source", "unknown")
        created = m.get("created_at", "")[:10]
        lines.append(f"• [{source}, {created}] {m['summary']}")

    return "\n".join(lines)


# ══════════════════════════════════
#  ONBOARDING
# ══════════════════════════════════

ONBOARDING_QUESTIONS = [
    {
        "id": "origin_story",
        "question": "Tell me about the moment you decided to build what you're building. Not the pitch version — the real one.",
        "memory_tag": "origin_story",
        "hint": "The version you'd tell a close friend at 1 AM, not an investor at noon.",
    },
    {
        "id": "mentor_conversation",
        "question": "What's one conversation with a mentor, advisor, or person you respect that changed how you see yourself or your work? What did they say?",
        "memory_tag": "mentor_conversation",
        "hint": "The words that stayed with you long after the conversation ended.",
    },
    {
        "id": "core_fear",
        "question": "What's the version of failure you're most afraid of? Not the company failing — the personal version of failing.",
        "memory_tag": "core_fear",
        "hint": "The fear you don't put in pitch decks.",
    },
    {
        "id": "key_relationships",
        "question": "Name 3–5 people who are most central to your life right now — co-founders, key team, family, close friends. What does each of them mean to you?",
        "memory_tag": "key_relationships",
        "hint": "Not their titles. What they actually mean to you.",
    },
    {
        "id": "identity_arc",
        "question": "Finish this sentence honestly: 'Before I was building this, I was the kind of person who...' What changed?",
        "memory_tag": "identity_arc",
        "hint": "The gap between who you were and who you're becoming.",
    },
    {
        "id": "conviction",
        "question": "What do you believe about your market/space that almost no one else believes yet? What are you betting on?",
        "memory_tag": "conviction",
        "hint": "The belief that makes smart people disagree with you.",
    },
    {
        "id": "self_pattern",
        "question": "What's a pattern you keep repeating in your work or relationships that you wish you could break?",
        "memory_tag": "self_pattern",
        "hint": "The thing you notice yourself doing, again.",
    },
    {
        "id": "success_definition",
        "question": "In your own words — not metrics, not milestones — what does success look like for you in 5 years? What does your life feel like?",
        "memory_tag": "success_definition",
        "hint": "Close your eyes. What does the morning look like?",
    },
]


def get_onboarding_status() -> Dict:
    """Return which questions have been answered."""
    if ONBOARDING_FILE.exists():
        return json.loads(ONBOARDING_FILE.read_text())
    return {"answered": []}


def _save_onboarding_status(status: Dict):
    ONBOARDING_FILE.write_text(json.dumps(status, indent=2))


async def store_onboarding_answer(api_key: str, question_id: str,
                                  answer: str) -> bool:
    """
    Store an onboarding answer as a high-priority memory.
    Source: "onboarding", priority: "high".
    """
    # Find the question
    question = None
    for q in ONBOARDING_QUESTIONS:
        if q["id"] == question_id:
            question = q
            break

    if not question:
        return False

    # Format for memory
    memory_text = f"Q: {question['question']}\nA: {answer}"

    # Embed and store
    embedding = await embed_text(api_key, memory_text)
    add_memory(
        summary=f"[Onboarding — {question['memory_tag']}] {answer[:300]}",
        raw_text=memory_text,
        source="onboarding",
        embedding=embedding,
        metadata={
            "priority": "high",
            "question_id": question_id,
            "memory_tag": question["memory_tag"],
        },
    )

    # Update onboarding status
    status = get_onboarding_status()
    if question_id not in status["answered"]:
        status["answered"].append(question_id)
    _save_onboarding_status(status)

    return True


def get_memory_stats() -> Dict:
    """Return memory store statistics."""
    memories = load_memories()
    sources: Dict[str, int] = {}
    oldest = None
    newest = None

    for m in memories:
        src = m.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
        created = m.get("created_at", "")
        if created:
            if oldest is None or created < oldest:
                oldest = created
            if newest is None or created > newest:
                newest = created

    return {
        "total": len(memories),
        "sources": sources,
        "oldest": oldest,
        "newest": newest,
    }
