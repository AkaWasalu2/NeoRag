"""
embeddings.py

Local embedding utilities.
"""

import os
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# lazy global cache so model loads once
# TODO: if we ever do multi-model routing, this becomes dict[name] -> model
_model = None


def get_model() -> SentenceTransformer:
    # note: model load can take a moment on cold start
    global _model
    if _model is None:
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        print(f"Loading embedding model: {model_name}")
        _model = SentenceTransformer(model_name)
    return _model


def embed_text(text: str) -> list[float]:
    """Embed one text string into a vector."""
    # yeah, wrapper is tiny, but keeps call sites cleaner
    model = get_model()
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embedding helper for indexing."""
    # FIXME maybe make batch_size configurable from env if we need tuning
    model = get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, batch_size=32, show_progress_bar=False)
    return embeddings.tolist()


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Cosine similarity in plain numpy."""
    # kept explicit instead of sklearn for less moving pieces
    a = np.array(vec_a)
    b = np.array(vec_b)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping word chunks.
    Overlap helps preserve context across boundaries.
    """
    words = text.split()  # quick tokenization, not linguistic, good enough here
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        start += chunk_size - overlap

        # avoid a tiny trailing chunk
        # "50" is arbitrary-ish, but reads better in results than tiny fragments
        if start < len(words) and len(words) - start < 50:
            last_chunk = " ".join(words[start:])
            if chunks:
                chunks[-1] = chunks[-1] + " " + last_chunk
            break

    return chunks
