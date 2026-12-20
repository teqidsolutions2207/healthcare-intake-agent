"""Embedding models.

- ``HashingEmbedder`` runs offline with no downloads or keys. It hashes words and word pairs
  into a fixed-size vector (the "hashing trick"). Good enough to rank a few policy documents,
  and fully deterministic, so tests are stable.
- ``OpenAIEmbedder`` uses a hosted embedding model for better semantic matching.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_STOPWORDS = set("""a an the and or but if of to in on at for from by with about as is are was were be been being
do does did can could should would will shall may might must i me my we our you your it its this that these those
what which who whom how when where why there here have has had not no yes please any some""".split())

# Small domain thesaurus so everyday words reach the policy wording.
_SYNONYMS = {
    "timing": "hour", "timings": "hour", "open": "hour", "close": "hour", "closes": "hour", "closed": "hour", "opening": "hour",
    "cost": "fee", "price": "fee", "charge": "fee", "charges": "fee", "much": "fee",
    "pay": "payment", "upi": "payment", "card": "payment", "cash": "payment",
    "kid": "child", "kids": "child", "son": "child", "daughter": "child", "baby": "child",
    "cancel": "cancellation", "reschedule": "cancellation",
    "record": "records", "report": "records",
    "first": "new", "register": "registration", "registering": "registration",
    "bring": "bring", "document": "id", "documents": "id",
}


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in _STOPWORDS:
            continue
        w = _SYNONYMS.get(w, w)
        out.append(_stem(w))
    return out


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vec = [0.0] * self.dim
        for feat in features:
            digest = hashlib.md5(feat.encode()).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        vec = [math.copysign(math.log1p(abs(v)), v) for v in vec]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class OpenAIEmbedder:
    def __init__(self, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI()
        self.model = model
        self.name = f"openai-{model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


def get_embedder(provider: str, openai_model: str = "text-embedding-3-small") -> Embedder:
    if provider == "openai":
        return OpenAIEmbedder(openai_model)
    return HashingEmbedder()
