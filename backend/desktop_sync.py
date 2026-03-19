"""
Local Desktop Daemon Sync for Thine.
Receives continuous, privacy-first text streams from the founder's local machine.
"""

from fastapi import APIRouter, HTTPException, Depends, Header
from pydantic import BaseModel
import logging

from memory_service import ingest_chunks

router = APIRouter(prefix="/api/ingest", tags=["Local Desktop Daemon"])
logger = logging.getLogger("thine.daemon")

class LocalStreamPayload(BaseModel):
    device_id: str
    context_type: str  # e.g., "zoom_meeting", "screen_ocr", "local_microphone"
    transcription_text: str
    duration_seconds: int
    active_window: str

@router.post("/ambient-stream")
async def receive_local_stream(
    payload: LocalStreamPayload, 
    authorization: str = Header(...)
):
    """
    The endpoint for the Mac/Windows daemon. 
    Receives chunked local transcripts every 3-5 minutes.
    """
    # In production, verify the daemon's auth token securely
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid daemon token")
        
    import os
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    if len(payload.transcription_text.strip()) < 50:
        return {"status": "ignored_too_short"}

    logger.info(f"Ambient Stream: Received {payload.duration_seconds}s of local audio from {payload.active_window}")

    formatted_chunk = f"[Local Audio - {payload.active_window}] {payload.transcription_text}"

    # Summarize and inject directly into the founder's Memory Vector Store
    await ingest_chunks(
        api_key=OPENAI_API_KEY,
        chunks=[formatted_chunk],
        source="desktop_daemon",
        metadata={
            "device": payload.device_id,
            "window": payload.active_window,
            "context": payload.context_type
        }
    )

    return {"status": "ingested", "bytes": len(payload.transcription_text)}