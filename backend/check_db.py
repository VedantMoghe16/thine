import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import AsyncGraphDatabase

# Force Python to find the .env file in this exact folder
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

async def peek_at_memories():
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    if not uri:
        print("❌ ERROR: Still can't find NEO4J_URI. Check your .env file!")
        return

    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    
    try:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (n)-[r]->(m)
                RETURN labels(n) AS source_label, n.name AS source, type(r) AS rel, m.name AS target
                ORDER BY r.timestamp DESC LIMIT 10
                """
            )
            records = await result.data()
            
            print("\n🔍 --- LATEST 10 MEMORIES IN YOUR BRAIN ---")
            if not records:
                print("❌ Graph is COMPLETELY EMPTY! The email never saved.")
            for rec in records:
                print(f"• ({rec['source_label']}) {rec['source']} [{rec['rel']}] {rec['target']}")

    finally:
        await driver.close()

asyncio.run(peek_at_memories())