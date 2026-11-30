"""Sentence embeddings for texts (optional: ``pip install vmfstream[encode]``)."""

import itertools
import re

import numpy as np

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])")


def split_sentences(text: str) -> list[str]:
    """A simple sentence splitter on end punctuation. Pass your own sentences for better splits."""
    return [s for s in (p.strip() for p in _SENTENCE_END.split(" ".join(text.split()))) if s]


class SentenceEncoder:
    """A frozen sentence encoder. A text is the mean of its unit sentence embeddings.

    This is the article feature of the paper: each sentence is embedded and normalised, and the
    article is their mean.

    Args:
        model: A sentence-transformers model name or path.
        device: Torch device; chosen automatically if ``None``.
    """

    def __init__(self, model: str = "sentence-transformers/all-roberta-large-v1", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)

    def encode(self, documents: list[str | list[str]], batch_size: int = 64) -> np.ndarray:
        """Embed documents, each a text or a list of its sentences.

        Returns:
            ``[n, D]`` embeddings, one per document.
        """
        sentences = [split_sentences(d) if isinstance(d, str) else list(d) for d in documents]
        lengths = [max(len(s), 1) for s in sentences]
        flat = [x for s in sentences for x in (s or [""])]
        unit = self.model.encode(flat, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
        bounds = np.cumsum([0, *lengths])
        return np.stack([unit[a:b].mean(0) for a, b in itertools.pairwise(bounds)])
