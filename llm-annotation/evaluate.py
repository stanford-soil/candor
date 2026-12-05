"""Compare topic-boundary methods against held-out human annotations.

For each transcript and each human annotator, the held-out annotator is the
reference. Each method is scored against that reference:

- human ceiling: every *other* human annotator of the same transcript
  (only transcripts with 2+ annotators contribute)
- llm: outputs/llm/<model>/<prompt>/<transcript_id>.json
- foote: embedding-based Foote novelty boundaries (see load_foote below)
- random: the same number of boundaries as the reference, placed uniformly
  at random (averaged over seeds)

Usage:
    export CANDOR_DATA_DIR=/path/to/candor-data
    python evaluate.py --llm outputs/llm/claude-sonnet-5-5/topic_boundaries_v1 --tolerance 1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from data import boundaries_by_annotator, load_human_annotations, load_transcript
from metrics import score


def load_llm(folder: Path) -> dict[str, set[int]]:
    out = {}
    for f in folder.glob("*.json"):
        d = json.loads(f.read_text())
        out[d["transcript_id"]] = {b["turn_id"] for b in d["boundaries"]}
    return out


def load_foote(path: Path | None) -> dict[str, set[int]]:
    """TODO: Foote outputs on the Drive (e.g. 0.1_foote_6_kernel_full_sample_tile_4_turn_split_sentences.csv)
    are at the sentence/tile level. Map their peaks back to turn_ids here once we pick a threshold/kernel.
    Expected return: {transcript_id: {turn_id, ...}}."""
    if path is None:
        return {}
    raise NotImplementedError("Map Foote novelty peaks to turn_ids (see docstring).")


def random_boundaries(n: int, turns: list[int], rng: random.Random) -> set[int]:
    candidates = turns[1:]
    return set(rng.sample(candidates, min(n, len(candidates))))


def evaluate(human, methods, tolerance: int, n_random: int = 20) -> pd.DataFrame:
    rows = []
    for tid, by_ann in human.items():
        try:
            turns = load_transcript(tid)["turn_id"].astype(int).tolist()
        except FileNotFoundError:
            continue
        for ann, ref in by_ann.items():
            others = {a: b for a, b in by_ann.items() if a != ann}
            for other, pred in others.items():
                rows.append({"transcript_id": tid, "reference": ann, "method": "human",
                             **score(pred, ref, turns, tolerance)})
            for name, preds in methods.items():
                if tid in preds:
                    rows.append({"transcript_id": tid, "reference": ann, "method": name,
                                 **score(preds[tid], ref, turns, tolerance)})
            rng = random.Random(hash((tid, ann)) & 0xFFFF)
            rand = [score(random_boundaries(len(ref), turns, rng), ref, turns, tolerance) for _ in range(n_random)]
            rows.append({"transcript_id": tid, "reference": ann, "method": "random",
                         **pd.DataFrame(rand).mean().to_dict()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[], help="one or more LLM output folders")
    ap.add_argument("--foote", default=None)
    ap.add_argument("--tolerance", type=int, default=1)
    ap.add_argument("--out", default="outputs/eval/results.csv")
    args = ap.parse_args()

    human = boundaries_by_annotator(load_human_annotations())
    methods = {f"llm:{Path(p).parent.name}/{Path(p).name}": load_llm(Path(p)) for p in args.llm}
    if args.foote:
        methods["foote"] = load_foote(Path(args.foote))

    df = evaluate(human, methods, args.tolerance)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # Compare methods only on transcripts every method covers.
    covered = df.groupby("transcript_id")["method"].nunique()
    full = covered[covered == df["method"].nunique()].index
    summary = (df[df.transcript_id.isin(full)]
               .groupby("method")[["precision", "recall", "f1", "pk", "windowdiff"]]
               .mean().sort_values("f1", ascending=False))
    print(f"Transcripts scored by every method: {len(full)}")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
