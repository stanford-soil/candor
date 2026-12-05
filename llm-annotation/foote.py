"""Embedding-based Foote novelty, as a graded turn-level baseline.

Reproduces the pipeline in analysis-full/scripts/0-get-tiled-utterance-embeddings.ipynb
and 1-calculate-foote-novelty.ipynb, without the hard-coded Drive paths:

1. Split turns longer than 30 s into roughly equal chunks at sentence boundaries.
2. Embed each chunk with all-MiniLM-L6-v2.
3. Average embeddings over tiles of `window` consecutive chunks, moving `slide`
   chunks at a time (Helen's setting: window=4, slide=4).
4. Compute the cosine self-similarity matrix of the tile sequence and convolve
   its diagonal with a checkerboard kernel of size `kernel` (Foote, 2000).
5. Normalize novelty to 0-1 within each transcript.

Each tile's novelty is assigned to the transcript turn where that tile starts,
which is where the method places a boundary. The result is a graded score
{turn_id: novelty}, the same form as the LLM and human scores.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def split_long_turns(turns: pd.DataFrame, max_seconds: float = 30.0) -> pd.DataFrame:
    rows = []
    for r in turns.sort_values("turn_id").itertuples(index=False):
        text = "" if pd.isna(r.utterance) else str(r.utterance)
        n_bins = max(1, math.ceil((r.stop - r.start) / max_seconds))
        if n_bins == 1:
            rows.append({"turn_id": r.turn_id, "utterance": text})
            continue
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        target = math.ceil(sum(len(s.split()) for s in sentences) / n_bins)
        chunk, count = [], 0
        for s in sentences:
            wc = len(s.split())
            if chunk and count + wc > target:
                rows.append({"turn_id": r.turn_id, "utterance": " ".join(chunk)})
                chunk, count = [s], wc
            else:
                chunk.append(s)
                count += wc
        if chunk:
            rows.append({"turn_id": r.turn_id, "utterance": " ".join(chunk)})
    return pd.DataFrame(rows)


def embed_chunks(turns: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    chunks = split_long_turns(turns)
    emb = _model().encode(chunks["utterance"].tolist(), show_progress_bar=False)
    return chunks, np.asarray(emb)


def novelty_scores(chunks: pd.DataFrame, emb: np.ndarray, kernel: int = 10,
                   window: int = 4, slide: int = 4) -> dict[int, float]:
    starts = list(range(0, len(chunks) - window + 1, slide))
    if len(starts) < 4:
        return {}
    tiles = np.vstack([emb[s:s + window].mean(axis=0) for s in starts])
    tiles = tiles / np.linalg.norm(tiles, axis=1, keepdims=True)
    S = tiles @ tiles.T
    n = len(tiles)
    k = max(1, kernel // 2)
    K = np.block([[np.ones((k, k)), -np.ones((k, k))], [-np.ones((k, k)), np.ones((k, k))]])
    nov = np.zeros(n)
    for i in range(k, n - k):
        nov[i] = np.sum(S[i - k:i + k, i - k:i + k] * K)
    nov = (nov - nov.min()) / (nov.max() - nov.min() + 1e-8)
    out: dict[int, float] = {}
    for i, s in enumerate(starts):
        t = int(chunks["turn_id"].iloc[s])
        out[t] = max(out.get(t, 0.0), float(nov[i]))
    return out
