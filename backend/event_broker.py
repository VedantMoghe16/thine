"""
Event Broker for Thine.
Uses Redis Pub/Sub to decouple ingestion from anomaly detection.
"""

import os
import json
import logging
import asyncio
from redis import asyncio as aioredis
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("thine.events")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# Global Redis connection pool
redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)

async def publish_event(topic: str, payload: dict):
    """
    Publish an event to the message broker.
    Topics: 'slack_ingested', 'meeting_ended', 'emotion_spike'
    """
    try:
        await redis_client.publish(topic, json.dumps(payload))
        logger.debug(f"Published event to {topic}")
    except Exception as e:
        logger.error(f"Failed to publish event: {e}")

async def listen_for_events(topic: str, callback_func):
    """
    Listen to a Redis topic and trigger the callback function.
    Runs continuously in the background.
    """
    pubsub = redis_client.pubsub()
    await pubsub.subscribe(topic)
    
    logger.info(f"Subscribed to topic: {topic}")
    
    try:
        async for message in pubsub.listen():
            if message["type"] == "message":
                payload = json.loads(message["data"])
                # Fire and forget the callback so we don't block the listener
                asyncio.create_task(callback_func(payload))
    except asyncio.CancelledError:
        await pubsub.unsubscribe(topic)
        logger.info(f"Unsubscribed from topic: {topic}")