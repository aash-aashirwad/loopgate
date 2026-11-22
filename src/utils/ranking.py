"""Optional query-relevance ranking backed by a lazily imported PyTorch."""

from __future__ import annotations

import hashlib
import re
from importlib import import_module
from typing import Any

_VECTOR_SIZE = 1_024
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _token_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _VECTOR_SIZE


def _hashed_vector(text: str) -> list[float]:
    vector = [0.0] * _VECTOR_SIZE
    for token in _TOKEN_PATTERN.findall(text.lower()):
        vector[_token_index(token)] += 1.0
    return vector


def rank_sources(
    query: str, sources: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Sort sources by cosine similarity to the query using local PyTorch tensors.

    ImportError propagates to the caller so deployments without the optional extra
    can retain provider ordering. Ties retain the original provider order.
    """
    if not sources:
        return []

    torch = import_module("torch")
    query_vector = torch.tensor(_hashed_vector(query), dtype=torch.float32)
    source_vectors = torch.tensor(
        [
            _hashed_vector(f"{item.get('title', '')} {item.get('content', '')}")
            for item in sources
        ],
        dtype=torch.float32,
    )
    scores = torch.nn.functional.cosine_similarity(
        query_vector.unsqueeze(0), source_vectors, dim=1
    ).tolist()
    ordered = sorted(
        enumerate(sources), key=lambda item: (-scores[item[0]], item[0])
    )
    return [source for _, source in ordered]
