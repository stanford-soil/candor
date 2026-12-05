"""Boundary-agreement metrics for topic segmentation.

Boundaries are sets of turn_ids where a new topic begins. A conversation is the
ordered list of its turn_ids.

- boundary_f1: precision/recall/F1 where a predicted boundary counts as a hit
  if it falls within `tolerance` turns of an unmatched reference boundary
  (one-to-one matching).
- pk / windowdiff: standard segmentation errors (Beeferman et al., 1999;
  Pevzner & Hearst, 2002). Lower is better. Window size defaults to half the
  mean reference segment length.
"""

from __future__ import annotations

from typing import Iterable, Sequence


def _positions(boundaries: Iterable[int], turns: Sequence[int]) -> list[int]:
    index = {t: i for i, t in enumerate(turns)}
    return sorted(index[b] for b in boundaries if b in index)


def boundary_f1(pred: Iterable[int], ref: Iterable[int], turns: Sequence[int], tolerance: int = 1) -> dict:
    p, r = _positions(pred, turns), _positions(ref, turns)
    unmatched = list(r)
    hits = 0
    for x in p:
        best = None
        for y in unmatched:
            if abs(x - y) <= tolerance and (best is None or abs(x - y) < abs(x - best)):
                best = y
        if best is not None:
            unmatched.remove(best)
            hits += 1
    precision = hits / len(p) if p else 0.0
    recall = hits / len(r) if r else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n_pred": len(p), "n_ref": len(r)}


def _indicator(boundaries: Iterable[int], turns: Sequence[int]) -> list[int]:
    pos = set(_positions(boundaries, turns))
    return [1 if i in pos else 0 for i in range(len(turns))]


def _window(ref_ind: list[int]) -> int:
    n_segments = sum(ref_ind) + 1
    return max(2, round(len(ref_ind) / n_segments / 2))


def pk(pred: Iterable[int], ref: Iterable[int], turns: Sequence[int], k: int | None = None) -> float:
    p, r = _indicator(pred, turns), _indicator(ref, turns)
    k = k or _window(r)
    n = len(turns) - k
    if n <= 0:
        return 0.0
    errors = sum((sum(r[i + 1:i + k + 1]) > 0) != (sum(p[i + 1:i + k + 1]) > 0) for i in range(n))
    return errors / n


def windowdiff(pred: Iterable[int], ref: Iterable[int], turns: Sequence[int], k: int | None = None) -> float:
    p, r = _indicator(pred, turns), _indicator(ref, turns)
    k = k or _window(r)
    n = len(turns) - k
    if n <= 0:
        return 0.0
    errors = sum(sum(r[i + 1:i + k + 1]) != sum(p[i + 1:i + k + 1]) for i in range(n))
    return errors / n


def score(pred, ref, turns, tolerance: int = 1) -> dict:
    out = boundary_f1(pred, ref, turns, tolerance)
    out["pk"] = pk(pred, ref, turns)
    out["windowdiff"] = windowdiff(pred, ref, turns)
    return out
