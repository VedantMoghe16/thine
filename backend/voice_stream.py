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

@router.websocket("/stream")
async def voice_stream(websocket: WebSocket):
    """
    Acts as a secure, bi-directional proxy between the frontend microphone/speaker
    and the OpenAI Realtime API.
    """
    await websocket.accept()
    
    import os
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        await websocket.close(code=1008, reason="API Key missing")
        return

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1"
    }

    try:
        # Open connection to OpenAI Realtime API
        async with websockets.connect(OPENAI_REALTIME_URL, additional_headers=headers) as openai_ws:
            
            # 1. Initialize the Session with Thine's persona and voice
            session_update = {
                "type": "session.update",
                "session": {
                    "modalities": ["audio", "text"],
                    "instructions": THINE_VOICE_PROMPT,
                    "voice": "nova", # Warm, empathetic female voice
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "turn_detection": {
                        "type": "server_vad", # Server-side Voice Activity Detection
                        "threshold": 0.5,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500
                    }
                }
            }
            await openai_ws.send(json.dumps(session_update))

            # 2. Start the morning greeting
            greeting_event = {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Start the morning call. Ask me how I am doing today."}]
                }
            }
            await openai_ws.send(json.dumps(greeting_event))
            await openai_ws.send(json.dumps({"type": "response.create"}))

            # 3. Define parallel listening tasks
            async def forward_to_openai():
                """Receive audio chunks from the browser and send to OpenAI."""
                try:
                    while True:
                        data = await websocket.receive_text()
                        client_event = json.loads(data)
                        
                        # The frontend sends base64 encoded PCM16 audio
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
                """Receive audio/text events from OpenAI and send to the browser."""
                try:
                    while True:
                        openai_message = await openai_ws.recv()
                        event = json.loads(openai_message)
                        
                        # Forward audio deltas directly to the frontend for playback
                        if event["type"] in ["response.audio.delta", "response.audio_transcript.delta", "response.done"]:
                            await websocket.send_text(json.dumps(event))
                            
                        # Handle interruption: OpenAI tells us speech started
                        elif event["type"] == "input_audio_buffer.speech_started":
                            # Tell the frontend to immediately stop playing any current audio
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