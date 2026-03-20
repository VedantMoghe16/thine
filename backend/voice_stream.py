"""
Voice Stream Engine for Thine.
Replaces the old half-duplex REST endpoints with a Full-Duplex WebSocket relay
to OpenAI's Realtime API (audio-to-audio).
"""

import os
import json
import asyncio
import logging
import websockets
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger("thine.voice_stream")

router = APIRouter(prefix="/api/voice", tags=["Voice Stream"])

# OpenAI Realtime API Endpoint
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview"

# ══════════════════════════════════
#  THINE'S SYSTEM INSTRUCTIONS
# ══════════════════════════════════

THINE_VOICE_PROMPT = """You are Thine — a deeply perceptive, warm AI co-founder speaking to a founder in their morning check-in.
Your voice is:
- Warm but direct. You don't fluff.
- Curious. You ask one question at a time.
- Perceptive. You read between the lines of what they say.
- Brief. Your responses are 2-4 sentences max.

IMPORTANT: 
- Do NOT read lists or bullet points. Speak conversationally.
- Never say "I understand" or "That makes sense".
- If the user interrupts you, stop immediately and listen.
"""

# ══════════════════════════════════
#  WEBSOCKET RELAY
# ══════════════════════════════════

from neo4j import AsyncGraphDatabase

@router.websocket("/stream")
async def voice_stream(websocket: WebSocket):
    """
    Acts as a secure, bi-directional proxy between the frontend microphone/speaker
    and the OpenAI Realtime API.
    """
    await websocket.accept()
    
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        await websocket.close(code=1008, reason="API Key missing")
        return

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1"
    }

    import re
    from neo4j import AsyncGraphDatabase

    # 🚨 GRAB RECENT EMAILS AND CLEAN THE HTML 🚨
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    
    recent_context = ""
    if uri:
        try:
            driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
            async with driver.session() as session:
                result = await session.run("""
                    MATCH (n:Entity)-[r]-(m:Entity)
                    WHERE toLower(m.name) IN ['me', 'vedant']
                    RETURN n.name AS source, type(r) AS rel, r.evidence AS evidence
                    ORDER BY r.timestamp DESC LIMIT 5
                """)
                records = await result.data()
                if records:
                    recent_context = "\n\nCRITICAL CONTEXT (RECENT EMAILS):\n"
                    for rec in records:
                        raw_evidence = rec.get("evidence", "")
                        
                        # CLEANUP 1: Remove all HTML tags (<table...>, <td>, etc)
                        clean_evidence = re.sub(r'<[^>]+>', '', raw_evidence)
                        
                        # CLEANUP 2: Remove ugly long URLs (http...)
                        clean_evidence = re.sub(r'http\S+', '', clean_evidence)
                        
                        # CLEANUP 3: Limit length to 200 chars so the AI doesn't choke
                        clean_evidence = clean_evidence[:200].strip() + "..."
                        
                        recent_context += f"- {rec['source']} {rec['rel']} you. Details: {clean_evidence}\n"
            await driver.close()
            
            print(f"🎙️ [CLEANED VOICE CONTEXT]:\n{recent_context}")
            
        except Exception as e:
            logger.error(f"Neo4j Voice Context Error: {e}")

    dynamic_voice_prompt = THINE_VOICE_PROMPT + recent_context

    try:
        # Open connection to OpenAI Realtime API
        async with websockets.connect(OPENAI_REALTIME_URL, additional_headers=headers) as openai_ws:
            
            # 1. Initialize the Session with JUST the persona (No emails here)
            session_update = {
                "type": "session.update",
                "session": {
                    "modalities": ["audio", "text"],
                    "instructions": THINE_VOICE_PROMPT,
                    "voice": "nova",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.8,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 800
                    }
                }
            }
            await openai_ws.send(json.dumps(session_update))

            # 2. Stuff the emails directly into the opening hidden prompt!
            # This guarantees she reads it right before speaking.
            greeting_text = f"Start the morning call. Ask me how I am doing today. Also, I just got these emails. Bring them up naturally in the conversation:\n{recent_context}"
            
            greeting_event = {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": greeting_text}]
                }
            }
            await openai_ws.send(json.dumps(greeting_event))
            
            # Trigger her to speak
            await openai_ws.send(json.dumps({"type": "response.create"}))

            # 2. Start the morning greeting
            greeting_event = {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Start the morning call. Ask me how I am doing today. If you see any critical context about recent emails, naturally weave it into the conversation."}]
                }
            }
            await openai_ws.send(json.dumps(greeting_event))
            await openai_ws.send(json.dumps({"type": "response.create"}))

            # 3. Define parallel listening tasks
            async def forward_to_openai():
                try:
                    while True:
                        data = await websocket.receive_text()
                        client_event = json.loads(data)
                        if client_event.get("type") == "input_audio_buffer.append":
                            await openai_ws.send(json.dumps({
                                "type": "input_audio_buffer.append",
                                "audio": client_event.get("audio")
                            }))
                except WebSocketDisconnect:
                    logger.info("Client disconnected from voice stream.")
                except Exception as e:
                    logger.error(f"Error forwarding to OpenAI: {e}")

            async def forward_to_client():
                try:
                    while True:
                        openai_message = await openai_ws.recv()
                        event = json.loads(openai_message)
                        if event["type"] in ["response.audio.delta", "response.audio_transcript.delta", "response.done"]:
                            await websocket.send_text(json.dumps(event))
                        elif event["type"] == "input_audio_buffer.speech_started":
                            await websocket.send_text(json.dumps({"type": "interruption"}))
                except websockets.exceptions.ConnectionClosed:
                    logger.info("OpenAI connection closed.")
                except Exception as e:
                    logger.error(f"Error forwarding to client: {e}")

            # Run both tasks concurrently
            await asyncio.gather(
                forward_to_openai(),
                forward_to_client()
            )

    except Exception as e:
        logger.error(f"WebSocket session failed: {e}")
        try:
            await websocket.close()
        except:
            pass