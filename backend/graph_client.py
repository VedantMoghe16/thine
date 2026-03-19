"""
Temporal Knowledge Graph Client for Thine.
Manages the async connection to Neo4j.
"""

import os
import logging
from neo4j import AsyncGraphDatabase
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("thine.graph")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

class GraphClient:
    def __init__(self):
        self.driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    async def close(self):
        await self.driver.close()

    async def setup_constraints(self):
        """Ensure entity names are unique to avoid duplicate nodes."""
        query = "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE"
        async with self.driver.session() as session:
            await session.run(query)
            logger.info("Graph constraints verified.")

graph_db = GraphClient()