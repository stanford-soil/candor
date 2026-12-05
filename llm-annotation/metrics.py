"""Metrics for comparing topic-boundary methods with human annotations.

We treat topic transitions as a latent property of each turn and each human
annotator as a noisy measurement of it: annotators broadly agree on where
shifts happen but differ in how many they mark (their threshold). So the main
metrics do not depend on how many boundaries a method marks:

- auc: how well a method's graded score for each turn separates turns a
  held-out annotator marked (within +/- tolerance turns) from turns they did
  not. 0.5 is chance.
- count_matched_f1: take the method's top-k turns, where k is the held-out
  annotator's own number of boundaries, and compute boundary F1 with tolerance.

Binary metrics (boundary F1 at the method's own count, Pk, WindowDiff) are kept
for comparison with the segmentation literature.

Scores are dicts {turn_id: score}; turns not in the dict score 0.
"""

from __future__ import annotations

from typing import Iterable, Sequence

# Confidence cutoff for binary metrics. 0.4 makes the LLM mark about as many
# boundaries as the average annotator on the dev split (19 vs 17-18 per transcript).
DEFAULT_THRESHOLD = 0.4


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


def _smoothed(scores: dict[int, float], turns: Sequence[int], tolerance: int) -> list[float]:
    """Max score within +/- tolerance turns, so a near miss is not scored as a miss."""
    raw = [scores.get(t, 0.0) for t in turns]
    n = len(raw)
    return [max(raw[max(0, i - tolerance):min(n, i + tolerance + 1)]) for i in range(n)]


def auc(scores: dict[int, float], ref: Iterable[int], turns: Sequence[int], tolerance: int = 1) -> float:
    """Probability that a turn the reference marked outscores a turn it did not (ties count half)."""
    s = _smoothed(scores, turns, tolerance)
    pos_idx = set(_positions(ref, turns))
    pos = [s[i] for i in pos_idx]
    neg = [s[i] for i in range(len(turns)) if i not in pos_idx]
    if not pos or not neg:
        return float("nan")
    # rank-based (Mann-Whitney) computation
    allv = sorted((v, lab) for v, lab in [(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rank_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(lab for _, lab in allv[i:j])
        i = j
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def top_k(scores: dict[int, float], k: int, turns: Sequence[int]) -> set[int]:
    order = sorted((t for t in turns if scores.get(t, 0) > 0), key=lambda t: -scores[t])
    return set(order[:k])


def score(scores: dict[int, float], ref: set[int], turns: Sequence[int], tolerance: int = 1,
          threshold: float = DEFAULT_THRESHOLD) -> dict:
    binary = {t for t, v in scores.items() if v >= threshold}
    own = boundary_f1(binary, ref, turns, tolerance)
    return {
        "auc": auc(scores, ref, turns, tolerance),
        "count_matched_f1": boundary_f1(top_k(scores, len(ref), turns), ref, turns, tolerance)["f1"],
        "f1": own["f1"],
        "precision": own["precision"],
        "recall": own["recall"],
        "n_pred": own["n_pred"],
        "n_ref": own["n_ref"],
        "pk": pk(binary, ref, turns),
        "windowdiff": windowdiff(binary, ref, turns),
    }
