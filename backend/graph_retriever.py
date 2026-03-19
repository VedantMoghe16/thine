"""
Temporal Graph Retriever.
Replaces the old RAG system. Pulls chronological context for Thine's system prompt.
"""

from graph_client import graph_db

async def get_temporal_context(query_entities: list[str]) -> str:
    """
    Given a list of entities (e.g. ['Arjun', 'Q3 Launch']), query Neo4j for 
    the chronological evolution of relationships involving them.
    """
    if not query_entities:
        return ""

    context_lines = []
    
    async with graph_db.driver.session() as session:
        for entity in query_entities:
            # Cypher query: Find all edges connected to this entity, ordered by time.
            # This is how Thine "sees" the trajectory.
            result = await session.run(
                """
                MATCH (n:Entity)-[r]-(m:Entity)
                WHERE n.name CONTAINS $entity OR m.name CONTAINS $entity
                RETURN n.name AS source, type(r) AS relationship, m.name AS target, 
                       r.timestamp AS time, r.evidence AS evidence
                ORDER BY r.timestamp DESC
                LIMIT 10
                """,
                entity=entity
            )
            
            records = await result.data()
            if records:
                context_lines.append(f"\nTimeline for '{entity}':")
                for rec in reversed(records): # Oldest to newest to show trajectory
                    date_short = rec['time'][:10] if rec['time'] else "Unknown"
                    context_lines.append(
                        f"  [{date_short}] {rec['source']} {rec['relationship']} {rec['target']} "
                        f"(Evidence: \"{rec['evidence']}\")"
                    )

    if not context_lines:
        return ""

    return "LONG-TERM GRAPH MEMORY (Chronological):\n" + "\n".join(context_lines)