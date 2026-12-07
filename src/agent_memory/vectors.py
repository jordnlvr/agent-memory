"""Deterministic local embeddings and their SQLite byte representation."""

from __future__ import annotations

import hashlib
import math
import re
import struct

_WORDS = re.compile(r"[^\W_]+")


def hash_embed(text: str, dims: int = 128) -> list[float]:
    """Hash words and character trigrams into a unit-length vector."""
    if dims <= 0:
        raise ValueError("dims must be positive")

    vector = [0.0] * dims

    def add(feature: str) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        hashed = int.from_bytes(digest, "little")
        index = (hashed >> 1) % dims
        vector[index] += 1.0 if hashed & 1 else -1.0

    normalized = " ".join(text.lower().split())
    for word in _WORDS.findall(normalized):
        add("word:" + word)

    if normalized:
        characters = " " + normalized + " "
        for index in range(len(characters) - 2):
            add("trigram:" + characters[index:index + 3])

    norm = math.hypot(*vector)
    return [component / norm for component in vector] if norm else vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return cosine similarity, or zero when either vector has zero norm."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimensions")
    norm_a, norm_b = math.hypot(*a), math.hypot(*b)
    if not norm_a or not norm_b:
        return 0.0
    score = math.fsum((x / norm_a) * (y / norm_b) for x, y in zip(a, b))
    return max(-1.0, min(1.0, score))


def pack_vector(vec: list[float]) -> bytes:
    """Pack a vector as little-endian float32 values."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    """Unpack little-endian float32 values."""
    return [component for (component,) in struct.iter_unpack("<f", blob)]
