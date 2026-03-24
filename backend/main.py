"""
main.py

Everything API-related is wired here.
Not super fancy, just app + routes + "call helper, return json".

Quick route map:
- GET /health
- POST /documents/upload-text
- POST /documents/upload-file
- GET /documents
- DELETE /documents/{id}
- POST /query
- GET /graph
- GET /graph/stats
"""

import uuid
import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from graph import get_db
from embeddings import embed_texts, chunk_text
from extractor import extract_entities_and_relations
from rag import query_rag

load_dotenv()

# NOTE: if startup ever feels "slow", it's probably model/db cold-start, not FastAPI itself.
app = FastAPI(
    title="Knowledge Graph RAG API",
    description="RAG system with Neo4j graph enrichment",
    version="1.0.0"
)

# frontend runs on these during local dev
# if someone changes frontend port, update this list
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# request payloads (minimal on purpose)

class QueryRequest(BaseModel):
    query: str

class TextUploadRequest(BaseModel):
    title: str
    content: str


# health check
# quick "is this alive + db reachable?"

@app.get("/health")
def health_check():
    """
    Tiny ping endpoint.
    Frontend hits this on load.
    """
    try:
        db = get_db()
        stats = db.get_graph_summary()
        return {
            "status": "ok",
            "neo4j": "connected",
            "graph_stats": stats
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neo4j connection failed: {str(e)}")


# document endpoints
# TODO: support pdf/docx later (for now .txt + pasted text only)

@app.post("/documents/upload-text")
async def upload_text(request: TextUploadRequest):
    """
    Ingest plain text and push all derived artifacts to Neo4j.
    Pipeline: store doc -> chunk -> embed -> extract -> connect.
    """
    db = get_db()
    # short id is enough for this app
    # yes collision chance exists in theory; practical risk is tiny for local usage
    doc_id = str(uuid.uuid4())[:8]

    try:
        # 1) save the raw document first
        db.store_document(doc_id, request.title, request.content)

        # 2) split into chunks (word-based, not token-based)
        chunks = chunk_text(request.content, chunk_size=200, overlap=30)
        if not chunks:
            raise HTTPException(status_code=400, detail="Document appears to be empty")

        # 3) embed in batch (way faster than one-by-one calls)
        embeddings = embed_texts(chunks)

        # 4) persist each chunk + vector
        # chunk_ids currently unused after this block; kept for debugging/history
        chunk_ids = []
        for i, (chunk_text_val, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc_id}_chunk_{i}"
            db.store_chunk(chunk_id, doc_id, chunk_text_val, embedding, i)
            chunk_ids.append(chunk_id)

        # 5) entity/relationship pass on full doc
        extraction = extract_entities_and_relations(request.content, doc_id)
        entities = extraction["entities"]
        relationships = extraction["relationships"]

        # 6) write graph nodes + edges
        if entities:
            db.store_entities(entities)
        if relationships:
            db.store_relationships(relationships)

        # 7) then link chunk->entity mentions using per-chunk extraction
        # yes this is a second extraction pass; intentional for chunk-level links
        for i, chunk_text_val in enumerate(chunks):
            chunk_extraction = extract_entities_and_relations(chunk_text_val, doc_id)
            chunk_entity_names = [e["name"] for e in chunk_extraction["entities"]]
            if chunk_entity_names:
                db.link_chunk_to_entities(f"{doc_id}_chunk_{i}", chunk_entity_names)

        return {
            "success": True,
            "doc_id": doc_id,
            "title": request.title,
            "chunks_created": len(chunks),
            "entities_extracted": len(entities),
            "relationships_extracted": len(relationships)
        }

    except Exception as e:
        # rollback-ish cleanup so we don't leave half-ingested docs
        # FIXME broad except is noisy, but this endpoint should fail "safe"
        try:
            db.delete_document(doc_id)
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


@app.post("/documents/upload-file")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload endpoint for .txt files only.
    It just reads bytes and forwards to upload_text().
    """
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are supported")

    content = await file.read()
    text = content.decode("utf-8", errors="ignore")

    if not text.strip():
        raise HTTPException(status_code=400, detail="File appears to be empty")

    # old leftover import from earlier internal testing style; harmless
    # (and yes, currently unused)
    from fastapi.testclient import TestClient
    title = file.filename.replace(".txt", "")

    # reuse exact same pipeline
    request = TextUploadRequest(title=title, content=text)
    return await upload_text(request)


@app.get("/documents")
def list_documents():
    """Return all uploaded documents."""
    db = get_db()
    docs = db.get_all_documents()
    return {"documents": docs}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    """Delete a document and all its associated chunks."""
    db = get_db()
    db.delete_document(doc_id)
    return {"success": True, "deleted": doc_id}


# query endpoint
# main one the UI cares about

@app.post("/query")
async def query(request: QueryRequest):
    """
    Ask a natural-language question against uploaded docs.
    Returns answer + retrieved chunks + graph context metadata.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        result = query_rag(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# graph endpoints for UI visualization/stats
# TODO maybe paginate graph nodes if it grows too much

@app.get("/graph")
def get_graph(limit: int = 50):
    """
    Return graph data (nodes + edges) for the frontend visualization.
    Limits to top N most connected entities.
    """
    db = get_db()
    graph_data = db.get_entity_graph(limit=limit)
    return graph_data


@app.get("/graph/stats")
def get_graph_stats():
    """Return counts of documents, chunks, entities, relationships."""
    db = get_db()
    return db.get_graph_summary()
