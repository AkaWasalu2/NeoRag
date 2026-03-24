"""
rag.py

RAG glue code.
Nothing magical: retrieve useful chunks, pull graph hints, build prompt,
optionally call OpenAI for final wording.
"""

import os
from dotenv import load_dotenv
from embeddings import embed_text, cosine_similarity
from graph import get_db
from extractor import extract_entities_and_relations

load_dotenv()

# top chunks we keep after scoring
# TODO expose this as env var once we start tuning per dataset size
TOP_K = 5


def retrieve_chunks(query: str) -> list[dict]:
    """
    Run a plain semantic search over all chunk embeddings.
    Returns top-k chunks sorted by similarity score.
    """
    db = get_db()

    # use same embedding model as indexing time
    query_embedding = embed_text(query)

    # all chunks are loaded, then ranked in python
    # yeah, this is O(n) over chunks; good enough for small/medium local graph
    all_chunks = db.get_all_chunks()

    if not all_chunks:
        return []

    scored = []  # [{id, text, doc_id, score}]
    for chunk in all_chunks:
        if not chunk.get("embedding"):
            continue
        score = cosine_similarity(query_embedding, chunk["embedding"])
        scored.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "doc_id": chunk["doc_id"],
            "score": round(score, 4)
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:TOP_K]


def get_graph_context(query: str) -> dict:
    """
    Pull graph-side context by extracting entities from the question first.
    """
    db = get_db()

    extraction = extract_entities_and_relations(query, "query")
    # NOTE: "query" doc_id is fake here, only needed to satisfy extractor output shape
    query_entities = [e["name"] for e in extraction["entities"]]

    if not query_entities:
        return {"entities_found": [], "graph_context": []}

    graph_context = db.get_entity_context(query_entities)

    return {
        "entities_found": query_entities,
        "graph_context": graph_context
    }


def build_prompt(query: str, chunks: list[dict], graph_context: dict) -> str:
    """
    Convert retrieval output into a single LLM prompt string.
    """
    chunks_text = "\n\n".join([
        f"[Chunk {i+1} | similarity: {c['score']}]\n{c['text']}"
        for i, c in enumerate(chunks)
    ])

    graph_text = ""
    if graph_context.get("graph_context"):
        graph_lines = []
        for item in graph_context["graph_context"]:
            entity = item.get("entity", "")
            related = item.get("related_entities", [])
            rel_types = item.get("relation_types", [])

            if related:
                # cap related entities so prompt doesn't explode
                graph_lines.append(
                    f"Entity '{entity}' is connected to: {', '.join(related[:5])} "
                    f"(via: {', '.join(set(rel_types[:3]))})"
                )

        if graph_lines:
            graph_text = "\n\nGraph Relationships:\n" + "\n".join(graph_lines)

    prompt = f"""You are a helpful assistant answering questions based on the provided document context.

Use the retrieved document chunks below to answer the question. If graph relationships are provided, use them to understand connections between concepts and give a more complete answer.

Retrieved Document Chunks:
{chunks_text}
{graph_text}

Question: {query}

Instructions:
- Answer based on the provided context only
- If the context doesn't contain enough info, say so
- Mention relevant connections from the graph relationships if they add value
- Be concise and direct

Answer:"""

    return prompt


def generate_answer(prompt: str) -> str:
    """
    Call OpenAI if key is present.
    If not, return a graceful fallback message.
    """
    api_key = os.getenv("OPENAI_API_KEY", "")

    if not api_key or api_key == "your_openai_api_key_here":
        # graceful no-key mode (still useful for debugging retrieval quality)
        return (
            "No OpenAI API key configured. "
            "The retrieved chunks above contain the relevant information. "
            "Add OPENAI_API_KEY to your .env file to enable AI-generated answers."
        )

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,  # keep answers tighter / less creative drift
            max_tokens=500
        )
        return response.choices[0].message.content

    except Exception as e:
        # not raising here on purpose: front-end still gets a coherent response payload
        return f"Error generating answer: {str(e)}. Check your OpenAI API key and quota."


def query_rag(query: str) -> dict:
    """
    End-to-end query pipeline used by /query endpoint.
    """
    chunks = retrieve_chunks(query)
    graph_data = get_graph_context(query)

    if not chunks:
        return {
            "answer": "No documents found in the knowledge base. Please upload some documents first.",
            "retrieved_chunks": [],
            "graph_context": [],
            "entities_found": []
        }

    prompt = build_prompt(query, chunks, graph_data)
    answer = generate_answer(prompt)

    return {
        "answer": answer,
        "retrieved_chunks": chunks,
        "graph_context": graph_data.get("graph_context", []),
        "entities_found": graph_data.get("entities_found", [])
    }
