import os
import asyncio
import httpx
from dotenv import load_dotenv

# Load the key from your .env file
load_dotenv()

async def check_openai_key():
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("❌ ERROR: Could not find OPENAI_API_KEY in your .env file.")
        return

    print(f"🔍 Found key starting with: {api_key[:8]}...")
    print("📡 Pinging OpenAI...")

    async with httpx.AsyncClient() as client:
        # We hit the 'models' endpoint because it's fast and costs $0.00
        response = await client.get(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}"}
        )

    if response.status_code == 200:
        print("✅ SUCCESS! Your OpenAI API key is active and ready to go.")
    elif response.status_code == 401:
        print("❌ ERROR 401: Unauthorized. Your key is invalid, expired, or typed incorrectly.")
    elif response.status_code == 429:
        print("⚠️ ERROR 429: Rate Limit Exceeded. Your account might be out of credits, or you need to add a billing method.")
    else:
        print(f"❓ UNKNOWN ERROR {response.status_code}: {response.text}")

asyncio.run(check_openai_key())