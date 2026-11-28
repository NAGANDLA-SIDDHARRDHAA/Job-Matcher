"""Embedding model loading. The model is loaded once, at startup."""
from sentence_transformers import SentenceTransformer


def load_model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)
