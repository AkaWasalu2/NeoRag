"""
graph.py

Neo4j access layer.
Everything database-ish goes through this file so the rest of the app can stay simple.
"""

import os
import json
from datetime import datetime
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()


class GraphDB:
    """
    Small wrapper around Neo4j driver.
    We create one instance and reuse it across requests.
    """

    def __init__(self):
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "password123")

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        print(f"Connected to Neo4j at {uri}")

        # safe to run every startup due IF NOT EXISTS
        # TODO move schema setup to migration step once this grows
        self._setup_schema()

    def close(self):
        self.driver.close()

    def _setup_schema(self):
        """
        Create constraints/indexes once.
        """
        with self.driver.session() as session:
            session.run("""
                CREATE CONSTRAINT doc_id_unique IF NOT EXISTS
                FOR (d:Document) REQUIRE d.id IS UNIQUE
            """)

            session.run("""
                CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
                FOR (c:Chunk) REQUIRE c.id IS UNIQUE
            """)

            session.run("""
                CREATE INDEX entity_name_index IF NOT EXISTS
                FOR (e:Entity) ON (e.name)
            """)

    # document ops ------------------------------------------------------------
    # (basic CRUD-ish)

    def store_document(self, doc_id: str, title: str, content: str) -> None:
        """Store/update a document node."""
        with self.driver.session() as session:
            session.run("""
                MERGE (d:Document {id: $id})
                SET d.title = $title,
                    d.content = $content,
                    d.created_at = $created_at
            """, id=doc_id, title=title, content=content,
                created_at=datetime.now().isoformat())

    def get_all_documents(self) -> list[dict]:
        """List documents (basic metadata only)."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (d:Document)
                RETURN d.id as id, d.title as title, d.created_at as created_at
                ORDER BY d.created_at DESC
            """)
            return [dict(r) for r in result]

    def delete_document(self, doc_id: str) -> None:
        """Delete document + chunks + connected relationships via DETACH."""
        with self.driver.session() as session:
            session.run("""
                MATCH (d:Document {id: $id})
                OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
                DETACH DELETE d, c
            """, id=doc_id)

    # chunk ops ---------------------------------------------------------------
    # chunks hold both text and serialized embedding

    def store_chunk(self, chunk_id: str, doc_id: str, text: str,
                    embedding: list[float], chunk_index: int) -> None:
        """
        Store chunk text + embedding.
        Embedding is kept as JSON string since we do similarity in Python.
        Neo4j vector search isn't used in this version.
        """
        with self.driver.session() as session:
            session.run("""
                MERGE (c:Chunk {id: $chunk_id})
                SET c.text = $text,
                    c.embedding = $embedding,
                    c.doc_id = $doc_id,
                    c.chunk_index = $chunk_index

                WITH c
                MATCH (d:Document {id: $doc_id})
                MERGE (d)-[:HAS_CHUNK]->(c)
            """,
            chunk_id=chunk_id,
            doc_id=doc_id,
            text=text,
            embedding=json.dumps(embedding),  # serialize list[float] -> str
            chunk_index=chunk_index)

    def get_all_chunks(self) -> list[dict]:
        """
        Fetch chunks with embedding payload restored as python lists.
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:Chunk)
                RETURN c.id as id, c.text as text,
                       c.embedding as embedding, c.doc_id as doc_id
            """)
            chunks = []
            for r in result:
                chunk = dict(r)
                if chunk["embedding"]:
                    # parse back for cosine similarity code in rag.py
                    chunk["embedding"] = json.loads(chunk["embedding"])
                chunks.append(chunk)
            return chunks

    def get_chunks_by_doc(self, doc_id: str) -> list[dict]:
        """Return ordered chunks for one doc."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:HAS_CHUNK]->(c:Chunk)
                RETURN c.id as id, c.text as text, c.chunk_index as chunk_index
                ORDER BY c.chunk_index
            """, doc_id=doc_id)
            return [dict(r) for r in result]

    # entity ops --------------------------------------------------------------
    # graph-specific helpers

    def store_entities(self, entities: list[dict]) -> None:
        """
        Store entities using MERGE, so repeated names collapse to one node.
        """
        with self.driver.session() as session:
            for entity in entities:
                session.run("""
                    MERGE (e:Entity {name: $name})
                    SET e.type = $type
                """, name=entity["name"], type=entity["type"])

    def store_relationships(self, relationships: list[dict]) -> None:
        """
        Write entity->entity relationships.
        Relation type is normalized/sanitized before being interpolated.
        """
        with self.driver.session() as session:
            for rel in relationships:
                relation_type = rel["relation"].replace(" ", "_").upper()
                relation_type = "".join(c for c in relation_type if c.isalnum() or c == "_")
                # FIXME relation types can still get weird/overly granular from noisy text

                session.run(f"""
                    MERGE (a:Entity {{name: $source}})
                    MERGE (b:Entity {{name: $target}})
                    MERGE (a)-[r:{relation_type}]->(b)
                    SET r.doc_id = $doc_id
                """, source=rel["source"], target=rel["target"], doc_id=rel["doc_id"])

    def link_chunk_to_entities(self, chunk_id: str, entity_names: list[str]) -> None:
        """Attach MENTIONS edges from chunk to matched entities."""
        with self.driver.session() as session:
            for name in entity_names:
                session.run("""
                    MATCH (c:Chunk {id: $chunk_id})
                    MATCH (e:Entity {name: $name})
                    MERGE (c)-[:MENTIONS]->(e)
                """, chunk_id=chunk_id, name=name)

    def get_entity_context(self, entity_names: list[str]) -> list[dict]:
        """
        For query-time enrichment: return neighboring entities and sample mentioning chunks.
        """
        if not entity_names:
            return []

        with self.driver.session() as session:
            result = session.run("""
                UNWIND $names AS entityName
                MATCH (e:Entity {name: entityName})
                OPTIONAL MATCH (e)-[r]-(related:Entity)
                OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e)
                RETURN e.name AS entity,
                       e.type AS entity_type,
                       collect(DISTINCT related.name) AS related_entities,
                       collect(DISTINCT type(r)) AS relation_types,
                       collect(DISTINCT c.text)[0..2] AS sample_chunks
            """, names=entity_names)
            return [dict(r) for r in result]

    def get_graph_summary(self) -> dict:
        """Small stats object used by health/dashboard."""
        with self.driver.session() as session:
            stats = session.run("""
                MATCH (d:Document) WITH count(d) AS docs
                MATCH (c:Chunk)    WITH docs, count(c) AS chunks
                MATCH (e:Entity)   WITH docs, chunks, count(e) AS entities
                OPTIONAL MATCH ()-[r]-() WITH docs, chunks, entities, count(r) AS rels
                RETURN docs, chunks, entities, rels
            """).single()

            if stats:
                return dict(stats)
            return {"docs": 0, "chunks": 0, "entities": 0, "rels": 0}

    def get_entity_graph(self, limit: int = 50) -> dict:
        """
        Graph-view payload: nodes + edges.
        We keep only most connected nodes so frontend graph stays readable.
        """
        with self.driver.session() as session:
            nodes_result = session.run("""
                MATCH (e:Entity)
                WITH e, size([(e)-[]-() | 1]) AS degree
                ORDER BY degree DESC
                LIMIT $limit
                RETURN e.name AS name, e.type AS type, degree
            """, limit=limit)

            nodes = [dict(r) for r in nodes_result]
            node_names = {n["name"] for n in nodes}

            edges_result = session.run("""
                MATCH (a:Entity)-[r]->(b:Entity)
                WHERE a.name IN $names AND b.name IN $names
                RETURN a.name AS source, b.name AS target, type(r) AS relation
                LIMIT 200
            """, names=list(node_names))

            edges = [dict(r) for r in edges_result]
            return {"nodes": nodes, "edges": edges}


# singleton-ish instance
# NOTE: simple module-global singleton; fine for this service size
_db_instance = None


def get_db() -> GraphDB:
    global _db_instance
    if _db_instance is None:
        _db_instance = GraphDB()
    return _db_instance
