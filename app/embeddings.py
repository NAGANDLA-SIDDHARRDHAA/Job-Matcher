"""Embedding model loading and batch embedding. The model is loaded once, at startup."""
from sentence_transformers import SentenceTransformer


def load_model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)


def embedding_text(title: str, company, description: str) -> str:
    """title + company + the (normalised) description. The model truncates at 256 tokens."""
    parts = [title, company or "", description]
    return ". ".join(p for p in parts if p)


def make_embedder(model: SentenceTransformer, batch_size: int = 32):
    """Return a function texts -> array of shape (len(texts), 384)."""

    def embed(texts):
        return model.encode(texts, batch_size=batch_size, show_progress_bar=False)

    return embed
