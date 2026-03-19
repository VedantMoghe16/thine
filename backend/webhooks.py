"""
Webhooks for Thine — Real-Time Ambient Capture.
Listens for live events from Slack and Google Workspace.
"""
import asyncio
ingestion_semaphore = asyncio.Semaphore(3)
import json
import os
import base64
import logging
from fastapi import APIRouter, Request, BackgroundTasks, HTTPException, Header
from typing import Optional
from integrations import fetch_gmail_by_history
from memory_service import ingest_chunks
from fastapi import BackgroundTasks

# Import our existing AI ingestion functions

router = APIRouter(prefix="/api/webhooks", tags=["Ambient Ingestion"])
logger = logging.getLogger("thine.ambient")

# ══════════════════════════════════
#  SLACK AMBIENT CAPTURE
# ══════════════════════════════════

@router.post("/slack")
async def slack_events(request: Request, background_tasks: BackgroundTasks):
    """
    Receives real-time messages from Slack Events API.
    Zero-click ingestion. The user just chats in Slack, Thine remembers.
    """
    body = await request.json()

    # 1. Slack URL Verification (required during initial app setup)
    if body.get("type") == "url_verification":
        return {"challenge": body.get("challenge")}

    # 2. Process real-time message events
    if body.get("type") == "event_callback":
        event = body.get("event", {})
        
        # Only process actual user messages, ignore bot messages or edits to prevent loops
        if event.get("type") == "message" and not event.get("bot_id") and not event.get("subtype"):
            user_id = event.get("user")
            channel_id = event.get("channel")
            text = event.get("text")
            ts = event.get("ts")
            
            logger.info(f"Ambient Capture: New Slack message in channel {channel_id}")
            
            # Offload the AI summarization and embedding to a background task
            # so we return 200 OK to Slack within their 3-second limit.
            background_tasks.add_task(
                process_ambient_slack_message, 
                user_id, channel_id, text, ts
            )

    return {"status": "ok"}


async def process_ambient_slack_message(user_id: str, channel_id: str, text: str, ts: str):
    """Background task: Summarize and embed the live Slack message."""
    import os
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    if len(text.strip()) < 20:
        return # Ignore tiny messages ("ok", "thanks")
        
    # Format for the chunker
    formatted_msg = f"[Live Slack] User {user_id}: {text}"
    
    # Send directly to the existing RAG ingestion pipeline
    await ingest_chunks(
        api_key=OPENAI_API_KEY,
        chunks=[formatted_msg],
        source="slack_ambient",
        metadata={"channel": channel_id, "timestamp": ts, "type": "realtime"}
    )
    await publish_event("ambient_ingested", {
        "sender": user_id,
        "current_valence": -0.6, # In reality, get this from your GoEmotions classifier
        "baseline_valence": 0.4  # In reality, query your DB for the 30-day average
    })


# ══════════════════════════════════
#  GMAIL AMBIENT CAPTURE (Pub/Sub)
# ══════════════════════════════════

@router.post("/gmail")
async def gmail_pubsub(request: Request, background_tasks: BackgroundTasks):
    """
    Receives push notifications from Google Cloud Pub/Sub.
    Instantly acknowledges the request so Google doesn't flood the server.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    message = body.get("message")
    if not message or "data" not in message:
        # Return 200 OK so Google drops it and stops retrying
        return {"status": "ignored", "reason": "No message data"}

    # Decode the base64 data securely
    try:
        decoded_bytes = base64.b64decode(message["data"])
        event_data = json.loads(decoded_bytes.decode("utf-8"))
    except Exception as e:
        logger.error(f"Failed to decode Gmail Pub/Sub data: {e}")
        return {"status": "error", "detail": "Decode failed"}

    email_address = event_data.get("emailAddress")
    history_id = event_data.get("historyId")

    if not email_address or not history_id:
        return {"status": "ignored", "reason": "Missing required fields"}

    logger.info(f"📬 Ambient Capture: Webhook triggered for {email_address} (ID: {history_id})")

    # Offload the heavy lifting to the background
    background_tasks.add_task(process_ambient_gmail, email_address, history_id)

    # Return IMMEDIATELY to free up the connection
    return {"status": "ok"}


import os
import re
import asyncio
from neo4j import AsyncGraphDatabase

async def process_ambient_gmail(email_address: str, history_id: str):
    """Fetches the email, forcefully writes the metadata to Neo4j, then asks AI to analyze the body."""
    print(f"\n🚀 [BACKGROUND] Task started for {email_address}")
    
    async with ingestion_semaphore:
        try:
            # 1. Fetch the email using your working bypass function
            new_emails = await asyncio.to_thread(fetch_gmail_by_history, email_address, history_id)
            
            if not new_emails:
                print("⚠️ [BACKGROUND] No emails returned. Aborting.")
                return

            # 2. Setup Neo4j Connection for Guaranteed Saving
            uri = os.getenv("NEO4J_URI")
            user = os.getenv("NEO4J_USER", "neo4j")
            password = os.getenv("NEO4J_PASSWORD")
            
            driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

            chunks = []
            async with driver.session() as session:
                for email in new_emails:
                    # Clean the sender name (e.g., "Quantum <vedant@gmail.com>" -> "quantum")
                    raw_sender = email.get('from', 'Unknown')
                    sender_name = re.sub(r'<.*?>', '', raw_sender).strip().lower()
                    if not sender_name:
                        sender_name = "unknown_sender"

                    subject = email.get('subject', 'No Subject')
                    body = email.get('body', '')

                    print(f"💾 [BACKGROUND] Force-saving factual memory: {sender_name} EMAILED you.")

                    # 3. THE GUARANTEED SAVE: Write the exact fact to the brain bypassing the AI's mood
                    await session.run("""
                        MERGE (s:Entity {name: $sender})
                        MERGE (u:Entity {name: 'me'})
                        MERGE (s)-[r:EMAILED {
                            subject: $subject,
                            evidence: $evidence,
                            timestamp: datetime()
                        }]->(u)
                    """, sender=sender_name, subject=subject, evidence=f"Subject: {subject} | Body: {body}")

                    # 4. Also format it for the AI to extract deeper meaning if it wants to
                    chunks.append(f"[Live Email] From: {raw_sender} | Subject: {subject}\n{body}")

            await driver.close()

            # 5. Let the AI do its optional deep analysis
            OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
            if chunks and OPENAI_API_KEY:
                print(f"🧠 [BACKGROUND] Sending email to AI for deeper graph analysis...")
                await ingest_chunks(
                    api_key=OPENAI_API_KEY,
                    chunks=chunks,
                    source="gmail_ambient",
                    metadata={"email": email_address, "historyId": history_id}
                )
            
            print("✅ [BACKGROUND] SUCCESS! Email permanently etched into the Knowledge Graph.\n")
                
        except Exception as e:
            import traceback
            print(f"❌ [BACKGROUND CRASH] The background task exploded: {e}")
            traceback.print_exc()