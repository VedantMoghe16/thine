import httpx
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
FILE_PATH = "saanvi_chat.txt" # Change this to your actual exported filename

async def inject_whatsapp():
    if not os.path.exists(FILE_PATH):
        print(f"❌ Error: Could not find {FILE_PATH}")
        return

    print(f"🚀 Reading {FILE_PATH}...")
    
    async with httpx.AsyncClient(timeout=None) as client:
        with open(FILE_PATH, "rb") as f:
            files = {"file": (FILE_PATH, f, "text/plain")}
            data = {"api_key": API_KEY}
            
            print("🧠 Pushing to Thine's Temporal Graph...")
            response = await client.post(
                "http://localhost:8000/api/ingest/whatsapp",
                data=data,
                files=files
            )
            
            if response.status_code == 200:
                result = response.json()
                print("✅ Success!")
                print(f"Parsed {result['messages_parsed']} raw messages.")
                print(f"Stored {result['chunks_stored']} conceptual nodes.")
            else:
                print(f"❌ Failed: {response.text}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(inject_whatsapp())