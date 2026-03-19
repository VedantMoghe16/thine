# demo_injector.py
import httpx
import time
import asyncio

async def inject_demo_data():
    async with httpx.AsyncClient() as client:
        print("🚀 Injecting ambient data into Thine...")

        # 1. Simulate an angry Slack message from Arjun (Should trigger Redis anomaly)
        print("📨 Simulating Slack Webhook (Arjun)...")
        await client.post("http://localhost:8000/api/webhooks/slack", json={
            "type": "event_callback",
            "event": {
                "type": "message",
                "user": "Arjun",
                "channel": "C12345",
                "text": "I'm exhausted. We keep changing the product roadmap and the engineering team is burning out. We need to lock this down today.",
                "ts": "1710000000.0001"
            }
        })
        time.sleep(2) # Give background tasks time to hit OpenAI and Neo4j

        # 2. Simulate a live audio transcript from the Desktop Daemon
        print("🎙️ Simulating Desktop Audio Stream (Zoom Meeting)...")
        await client.post("http://localhost:8000/api/ingest/ambient-stream", 
            headers={"Authorization": "Bearer local-demo-token"},
            json={
                "device_id": "macbook-pro",
                "context_type": "zoom_meeting",
                "active_window": "Zoom - Q3 Planning",
                "duration_seconds": 120,
                "transcription_text": "Meera, I agree with you. I think we are making decisions from a place of fear instead of conviction. Let's kill the enterprise feature and focus entirely on the consumer app. I'll tell the team tomorrow."
            }
        )
        print("✅ Data injected! Check your Thine UI.")

if __name__ == "__main__":
    asyncio.run(inject_demo_data())