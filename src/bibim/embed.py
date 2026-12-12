"""Embedding: KURE-v1 embeddings (frozen, never trained here). Unit-length vectors, so a dot product is the cosine."""
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

KURE = Path.home() / ".cache/huggingface/hub/models--nlpai-lab--KURE-v1/snapshots/8b418a58414668e75532ed045c22d9ca018ae2b2"


@lru_cache(maxsize=2)
def model(device="cpu"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(KURE), device=device, local_files_only=True)


_CACHES = {}          # cache file -> {text: float16 vector}, read once per process


def embed(texts, device="cpu", batch_size=64, cache=None):
    """-> (len(texts), dim) float32, L2-normalized. Repeated texts are encoded once.

    cache: a file path; vectors already there are reused and new ones are added."""
    key = str(cache) if cache is not None else None
    if key not in _CACHES:
        _CACHES[key] = pickle.loads(Path(cache).read_bytes()) if key and Path(cache).exists() else {}
    known = _CACHES[key]
    new = [t for t in dict.fromkeys(texts) if t not in known]
    if new:
        new.sort(key=len)                       # similar lengths per batch: less padding
        vecs = model(device).encode(new, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        known.update(zip(new, np.asarray(vecs, dtype=np.float16)))
        if key:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            Path(cache).write_bytes(pickle.dumps(known))
    out = np.stack([known[t] for t in texts]).astype(np.float32)
    if key is None:
        known.clear()                           # without a file nothing is kept
    return out / np.linalg.norm(out, axis=1, keepdims=True)
