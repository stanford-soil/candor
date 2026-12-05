"""Compare topic-boundary methods against held-out human annotations.

Each human annotator of a transcript is held out in turn as the reference.
Every method gives a graded score per turn and is scored against that
reference (see metrics.py):

- humans (leave-one-out): the share of the *other* annotators who marked each
  turn. With few annotators per transcript this is a noisy estimate of the
  latent boundary strength, so treat it as a rough ceiling.
- llm: outputs/llm/<model>/<prompt>/<transcript_id>.json, using each
  boundary's confidence (or 1.0 if the prompt gave none)
- foote: embedding-based Foote novelty (see foote.py)
- random: uniform random scores

Usage:
    export CANDOR_DATA_DIR=/path/to/candor-data
    python evaluate.py --split dev --foote --llm outputs/llm/claude-opus-5-5/topic_boundaries
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from data import boundaries_by_annotator, load_aligned_annotations, load_transcript
from metrics import score

METRICS = ["auc", "count_matched_f1", "f1", "precision", "recall", "pk", "windowdiff"]


def load_llm(folder: Path) -> dict[str, dict[int, float]]:
    out = {}
    for f in folder.glob("*.json"):
        d = json.loads(f.read_text())
        out[d["transcript_id"]] = {int(b["turn_id"]): float(b.get("confidence", 1.0)) for b in d["boundaries"]}
    return out


def foote_scores(transcript_ids, kernel: int = 4, slide: int = 4) -> dict[str, dict[int, float]]:
    """Graded Foote novelty per turn (see foote.py). Defaults are Helen's tiling
    (4-turn tiles, no overlap) with the kernel size that did best on dev."""
    from foote import embed_chunks, novelty_scores

    return {t: novelty_scores(*embed_chunks(load_transcript(t)), kernel=kernel, window=4, slide=slide)
            for t in transcript_ids}


def evaluate(human, methods, tolerance: int = 1, n_random: int = 20, threshold: float | None = None) -> pd.DataFrame:
    rows = []
    thr = {} if threshold is None else {"threshold": threshold}
    for tid, by_ann in human.items():
        if len(by_ann) < 2:
            continue  # need at least one other annotator for the human ceiling
        turns = load_transcript(tid)["turn_id"].astype(int).tolist()
        for ann, ref in by_ann.items():
            others = [b for a, b in by_ann.items() if a != ann]
            loo = {t: sum(t in b for b in others) / len(others) for t in set().union(*others)}
            rows.append({"transcript_id": tid, "reference": ann, "method": "humans (leave-one-out)",
                         "n_other_annotators": len(others), **score(loo, ref, turns, tolerance)})
            for name, preds in methods.items():
                if tid in preds:
                    rows.append({"transcript_id": tid, "reference": ann, "method": name,
                                 **score(preds[tid], ref, turns, tolerance, **thr)})
            rng = random.Random(f"{tid}-{ann}")
            rand = [score({t: rng.random() for t in turns}, ref, turns, tolerance) for _ in range(n_random)]
            rows.append({"transcript_id": tid, "reference": ann, "method": "random",
                         **pd.DataFrame(rand).mean(numeric_only=True).to_dict()})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Average over references within a transcript, then over transcripts (so long or
    heavily annotated transcripts do not dominate). Only transcripts every method covers."""
    covered = df.groupby("transcript_id")["method"].nunique()
    full = covered[covered == df["method"].nunique()].index
    d = df[df.transcript_id.isin(full)]
    per_tid = d.groupby(["method", "transcript_id"])[METRICS].mean()
    out = per_tid.groupby("method").mean()
    out["n_transcripts"] = per_tid.groupby("method").size()
    return out.sort_values("auc", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[], help="one or more LLM output folders")
    ap.add_argument("--foote", action="store_true", help="include the Foote novelty baseline")
    ap.add_argument("--foote-kernel", type=int, default=4)
    ap.add_argument("--tolerance", type=int, default=1)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--threshold", type=float, default=None, help="confidence cutoff for F1, Pk and WindowDiff (default: metrics.DEFAULT_THRESHOLD)")
    ap.add_argument("--out", default="outputs/eval/results.csv")
    args = ap.parse_args()

    from splits import transcripts_in

    human = boundaries_by_annotator(load_aligned_annotations())
    keep = set(transcripts_in(args.split, human))
    human = {t: v for t, v in human.items() if t in keep}
    methods = {f"llm:{Path(p).parent.name}/{Path(p).name}": load_llm(Path(p)) for p in args.llm}
    if args.foote:
        methods[f"foote (kernel {args.foote_kernel})"] = foote_scores(
            [t for t, v in human.items() if len(v) > 1], kernel=args.foote_kernel)

    df = evaluate(human, methods, args.tolerance, threshold=args.threshold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"split={args.split}  tolerance=±{args.tolerance} turns")
    print(summarize(df).round(3).to_string())


if __name__ == "__main__":
    main()
