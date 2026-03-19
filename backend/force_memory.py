import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import AsyncGraphDatabase

# Load the exact same .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

async def force_inject_memory():
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    print("🔌 Connecting to Neo4j AuraDB...")
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    
    try:
        async with driver.session() as session:
            # We are manually writing the exact data we want the AI to know
            await session.run("""
                MERGE (a:Entity {name: 'quantum'})
                MERGE (b:Entity {name: 'vedant'})
                MERGE (a)-[r:MAILED {
                    evidence: 'Quantum emailed Vedant saying: The contract is ready.', 
                    timestamp: datetime()
                }]->(b)
            """)
            print("✅ FORCE INJECT SUCCESS: Quantum memory permanently etched into the brain!")
    except Exception as e:
        print(f"❌ DATABASE ERROR: {e}")
    finally:
        await driver.close()

asyncio.run(force_inject_memory())