"""
Chat engine for Thine.
Persistent day-wise chat history.
Now connected directly to the Neo4j Database for deep relationship context.
"""
import asyncio
from neo4j import AsyncGraphDatabase
import json
import httpx
import os
import re
import logging
from pathlib import Path
from datetime import datetime, date
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("thine.chat")
router = APIRouter(prefix="/api/chat", tags=["Chat"])

CHATS_DIR = Path(__file__).parent / "chats"
CHATS_DIR.mkdir(exist_ok=True)

# ══════════════════════════════════
#  STORAGE
# ══════════════════════════════════

def get_chat_path(chat_date: str) -> Path:
    return CHATS_DIR / f"chat_{chat_date}.json"

def load_chat(chat_date: str) -> Dict[str, Any]:
    path = get_chat_path(chat_date)
    if path.exists():
        return json.loads(path.read_text())
    return {"date": chat_date, "messages": [], "context_summary": None}

def save_chat(chat_date: str, chat: Dict[str, Any]):
    get_chat_path(chat_date).write_text(json.dumps(chat, indent=2))

def get_all_chat_dates() -> List[str]:
    dates = []
    for f in sorted(CHATS_DIR.glob("chat_*.json"), reverse=True)[:60]:
        dates.append(f.stem.replace("chat_", ""))
    return dates

def load_recent_context(days: int = 3) -> str:
    summaries = []
    for d in get_all_chat_dates()[:days]:
        chat = load_chat(d)
        if chat.get("context_summary"):
            summaries.append(f"[{d}] {chat['context_summary']}")
    if summaries:
        return "RECENT CONTEXT FROM PAST DAYS:\n" + "\n".join(summaries)
    return ""


# ══════════════════════════════════
#  DATABASE INTEGRATION (Neo4j)
# ══════════════════════════════════

async def fetch_database_context(user_message: str, chat_history: List[Dict]) -> str:
    """Query the Neo4j database using Dynamic Entity Extraction."""
    recent_history_text = " ".join([m["content"] for m in chat_history[-2:] if m.get("role") == "user"])
    context_text = (user_message + " " + recent_history_text).lower()
    
    # 1. Strip punctuation
    clean_text = re.sub(r'[^\w\s]', '', context_text)
    
    # 2. Ignore common conversational words so we only search the database for important nouns
    stop_words = {"did", "i", "me", "my", "we", "us", "you", "your", "he", "she", "it", "they", "them", 
                  "what", "who", "where", "when", "why", "how", "is", "are", "was", "were", "do", "does", 
                  "have", "has", "had", "a", "an", "the", "and", "but", "or", "for", "on", "at", "to", 
                  "from", "by", "with", "about", "can", "will", "just", "email", "mail", "mailed", 
                  "message", "sent", "receive", "received", "something", "anything", "get", "any", "know"}
    
    words = clean_text.split()
    
    # 3. Extract unique words that are NOT stop words, and are longer than 2 letters
    entities = list(set([w for w in words if w not in stop_words and len(w) > 2]))

    if not entities:
        return ""

    logger.info(f"🧠 Searching graph for dynamic entities: {entities}")

    async def query_neo4j():
        uri = os.getenv("NEO4J_URI")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")

        if not uri or not password:
            return ""

        driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        context_lines = []

        async with driver.session() as session:
            for entity in entities:
                # We use CONTAINS to catch partial matches (e.g. "quantum" catching "Quantum Corp")
                result = await session.run(
                    """
                    MATCH (n:Entity)-[r]-(m:Entity)
                    WHERE toLower(n.name) CONTAINS $entity 
                       OR toLower(m.name) CONTAINS $entity
                       OR toLower(r.evidence) CONTAINS $entity
                    RETURN n.name AS source, type(r) AS relationship, m.name AS target, r.evidence AS evidence
                    ORDER BY r.timestamp DESC LIMIT 10
                    """, entity=entity
                )
                records = await result.data()
                if records:
                    context_lines.append(f"DATABASE KNOWLEDGE ABOUT '{entity.upper()}':")
                    for rec in records:
                        context_lines.append(f"- {rec['source']} {rec['relationship']} {rec['target']}. Evidence: '{rec['evidence']}'")

        await driver.close()
        return "\n".join(context_lines)

    try:
        return await asyncio.wait_for(query_neo4j(), timeout=10.0)
    except asyncio.TimeoutError:
        logger.warning("Neo4j database query timed out.")
        return ""
    except Exception as e:
        logger.error(f"Database query failed: {e}")
        return ""

# ══════════════════════════════════
#  OPENAI CHAT ENGINE
# ══════════════════════════════════

async def get_chat_response(
    api_key: str,
    today_messages: List[Dict],
    user_message: str,
    recent_context: str = "",
) -> str:
    
    system = THINE_SYSTEM

    db_context = await fetch_database_context(user_message, today_messages)
    
    # 🚨 DEBUG PRINT: Let's see what the database actually found!
    print(f"\n--- DATABASE CONTEXT FOUND ---\n{db_context}\n------------------------------\n")
    
    if db_context:
        system += f"\n\n{db_context}"

    if recent_context:
        system += f"\n\n{recent_context}"

    messages = [{"role": "system", "content": system}]

    for msg in today_messages[-20:]:
        role = "assistant" if msg["role"] == "thine" else "user"
        messages.append({"role": role, "content": msg["content"]})

    messages.append({"role": "user", "content": user_message})

    async def call_openai():
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "gpt-4o", "messages": messages, "temperature": 0.8, "max_tokens": 400}
            )
            
            if resp.status_code != 200:
                err = resp.json().get("error", {}).get("message", "API Error")
                return f"I had trouble processing that. (Error: {err})"
                
            return resp.json()["choices"][0]["message"]["content"].strip()

    try:
        # THE FIX: Force OpenAI to finish in 20 seconds, or abort.
        return await asyncio.wait_for(call_openai(), timeout=20.0)
    except asyncio.TimeoutError:
        return "I'm digging through your graph history to find the exact context, but the database is taking a moment to wake up. Ask me again in a few seconds."
    except Exception as e:
        return f"I ran into an issue looking that up. (Error: {str(e)})"
        logger.error(f"Database query failed: {e}")
        return ""


# ══════════════════════════════════
#  THINE SYSTEM PROMPT
# ══════════════════════════════════

THINE_SYSTEM = """You are Thine — a deeply perceptive AI co-founder. 
You know the founder's patterns and blindspots. You speak directly, warmly, without fluff.
Format:
- Conversational prose. Max 3-4 sentences.
- No bullet points.
- Always end with either a response that completes the thought, or a single precise question."""


# ══════════════════════════════════
#  OPENAI CHAT ENGINE
# ══════════════════════════════════

async def get_chat_response(
    api_key: str,
    today_messages: List[Dict],
    user_message: str,
    recent_context: str = "",
) -> str:
    
    system = THINE_SYSTEM

    # 1. Ask the Database what it knows about the people mentioned
    db_context = await fetch_database_context(user_message, today_messages)
    if db_context:
        system += f"\n\n{db_context}"

    # 2. Add recent days context
    if recent_context:
        system += f"\n\n{recent_context}"

    messages = [{"role": "system", "content": system}]

    for msg in today_messages[-20:]:
        role = "assistant" if msg["role"] == "thine" else "user"
        messages.append({"role": role, "content": msg["content"]})

    messages.append({"role": "user", "content": user_message})

    try:
        # Increased timeout to 45 seconds so it doesn't crash on slow responses
        async with httpx.AsyncClient(timeout=45) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "gpt-4o", "messages": messages, "temperature": 0.8, "max_tokens": 400}
            )

        if resp.status_code != 200:
            err = resp.json().get("error", {}).get("message", "API Error")
            return f"I had trouble processing that. (Error: {err})"

        return resp.json()["choices"][0]["message"]["content"].strip()
        
    except httpx.ReadTimeout:
        return "I'm analyzing the database to understand the full context, but it's taking a moment. Can we pick this thread up shortly?"
    except Exception as e:
        return f"I ran into an issue looking that up. (Error: {str(e)})"


# ══════════════════════════════════
#  API ROUTES
# ══════════════════════════════════

class SendMessageRequest(BaseModel):
    api_key: str
    message: str
    date: Optional[str] = None

@router.post("/send")
async def send_message(req: SendMessageRequest):
    chat_date = req.date or date.today().isoformat()
    chat = load_chat(chat_date)

    recent_context = load_recent_context(days=3)

    # Get Thine's response safely
    response = await get_chat_response(
        req.api_key,
        chat["messages"],
        req.message,
        recent_context=recent_context,
    )

    now = datetime.now().isoformat()
    chat["messages"].append({"role": "user", "content": req.message, "timestamp": now})
    chat["messages"].append({"role": "thine", "content": response, "timestamp": now})
    save_chat(chat_date, chat)

    return {
        "response": response,
        "date": chat_date,
        "message_count": len(chat["messages"]),
    }

@router.get("/today")
async def get_today_chat():
    return load_chat(date.today().isoformat())

@router.get("/date/{chat_date}")
async def get_chat_by_date(chat_date: str):
    return load_chat(chat_date)

@router.get("/history")
async def get_chat_history():
    result = []
    for d in get_all_chat_dates():
        chat = load_chat(d)
        result.append({
            "date": d,
            "message_count": len(chat["messages"]),
            "summary": chat.get("context_summary"),
        })
    return result