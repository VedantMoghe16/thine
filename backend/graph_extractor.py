"""
Temporal Graph Extractor.
Uses GPT-4o to parse ambient text into Nodes and Edges with timestamps.
"""

import json
import httpx
import logging
from datetime import datetime
from typing import List, Dict

from graph_client import graph_db

logger = logging.getLogger("thine.graph_extractor")

async def extract_graph_data(api_key: str, text: str, source: str) -> Dict:
    """Force GPT-4o to extract nodes and relationships from ambient context."""
    
    prompt = f"""You are Thine's cognitive extractor. Analyze this ambient context from the founder.
Extract the core entities (People, Projects, Emotions, Concepts) and the relationships between them.

Context Source: {source}
Text: "{text[:4000]}"

Respond ONLY in valid JSON matching this schema exactly:
{{
  "entities": [
    {{"id": "E1", "label": "Person", "name": "Arjun"}},
    {{"id": "E2", "label": "Project", "name": "Q3 Launch"}},
    {{"id": "E3", "label": "Emotion", "name": "Burnout"}}
  ],
  "relationships": [
    {{"source": "E1", "type": "IS_STRESSING_ABOUT", "target": "E2", "evidence": "Arjun pushed back hard on the timeline"}},
    {{"source": "Founder", "type": "FEELING", "target": "E3", "evidence": "I haven't slept more than 5 hours"}}
  ]
}}

Rules:
- 'label' must be one of: Person, Project, Emotion, Company, Concept, Decision.
- 'type' must be an UPPERCASE relationship (e.g., WORKING_ON, FRUSTRATED_BY, AGREED_TO).
- Always include 'Founder' as an entity if the text implies the user's perspective.
- 'evidence' must be a short quote justifying the relationship.
"""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,  # Low temperature for strict schema adherence
                "response_format": {"type": "json_object"}
            }
        )

    if resp.status_code != 200:
        logger.error("Failed to extract graph data from GPT-4o")
        return {"entities": [], "relationships": []}

    raw = resp.json()["choices"][0]["message"]["content"]
    return json.loads(raw)


async def ingest_into_graph(api_key: str, text: str, source: str):
    """The main ingestion function: Extracts data and writes to Neo4j."""
    
    graph_data = await extract_graph_data(api_key, text, source)
    if not graph_data.get("entities") or not graph_data.get("relationships"):
        return

    timestamp = datetime.now().isoformat()
    
    # Map local IDs (E1, E2) to actual names for edge creation
    id_to_name = {ent["id"]: ent["name"] for ent in graph_data["entities"]}
    # Ensure Founder is mapped
    id_to_name["Founder"] = "Founder"

    async with graph_db.driver.session() as session:
        # 1. Merge Entities (Create if not exists)
        for ent in graph_data["entities"]:
            await session.run(
                f"""
                MERGE (n:Entity {{name: $name}})
                SET n:{ent['label']}
                """,
                name=ent["name"]
            )
            
        # 2. Create Temporal Edges
        for rel in graph_data["relationships"]:
            source_name = id_to_name.get(rel["source"], rel["source"])
            target_name = id_to_name.get(rel["target"], rel["target"])
            rel_type = rel["type"].replace(" ", "_").upper()
            
            await session.run(
                f"""
                MATCH (a:Entity {{name: $source_name}})
                MATCH (b:Entity {{name: $target_name}})
                CREATE (a)-[r:{rel_type} {{
                    timestamp: $timestamp, 
                    source: $source, 
                    evidence: $evidence
                }}]->(b)
                """,
                source_name=source_name,
                target_name=target_name,
                timestamp=timestamp,
                source=source,
                evidence=rel["evidence"]
            )
            
    logger.info(f"Graph ingestion complete: Added {len(graph_data['relationships'])} temporal edges.")