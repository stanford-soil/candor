"""Validation of LLM topic boundaries beyond accuracy against held-out annotators.

Three checks, each comparing one or more LLM output folders with the human annotations:

1. Pairwise agreement. Chance-corrected boundary F1 (kappa) for every human-human
   pair and every LLM-human pair on the same transcripts. Chance is the mean F1 of
   randomly placed boundaries with the same counts, so annotators who mark more or
   fewer boundaries are compared fairly. Also a paired comparison: for each
   annotator, agreement with the LLM minus agreement with the other humans.
2. Timing. Where the gap before a boundary turn falls in the transcript's distribution
   of inter-turn gaps (percentile; 0.5 = no difference). The LLM never sees timing.
3. Boundary types. Boundaries marked by both sources, by humans only and by the LLM
   only, with turn length and question rate for each, and recall of human-only
   boundaries on long turns.

Usage:
    python validate.py --llm outputs/llm/claude-opus-5-5/topic_boundaries
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import metrics
from data import boundaries_by_annotator, load_aligned_annotations, load_transcript
from evaluate import load_llm

TOL = 1


def _f1(a, b, turns) -> float:
    return metrics.boundary_f1(a, b, turns, TOL)["f1"]


def _chance_f1(na: int, nb: int, turns, rng, n: int = 300) -> float:
    if na == 0 or nb == 0:
        return 0.0
    return float(np.mean([
        _f1(set(rng.choice(turns, na, replace=False)), set(rng.choice(turns, nb, replace=False)), turns)
        for _ in range(n)
    ]))


def _kappa(a, b, turns, rng) -> tuple[float, float, float]:
    o = _f1(a, b, turns)
    e = _chance_f1(len(a), len(b), turns, rng)
    return o, e, (o - e) / (1 - e) if e < 1 else 0.0


def _turn_table(tid: str) -> pd.DataFrame:
    df = load_transcript(tid).reset_index(drop=True)
    df["gap"] = df.start - df.stop.shift(1)
    df["gap_pct"] = df.gap.rank(pct=True)
    df["words"] = df.utterance.fillna("").astype(str).str.split().str.len()
    df["question"] = df.utterance.fillna("").astype(str).str.contains(r"\?")
    return df


def _boot_mean(per_t: pd.Series, n: int = 5000) -> tuple[float, float, float]:
    boots = [per_t.sample(len(per_t), replace=True, random_state=i).mean() for i in range(n)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return per_t.mean(), lo, hi


def run(llm_dirs: list[Path], threshold: float, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    human = boundaries_by_annotator(load_aligned_annotations())
    methods = {d.name: load_llm(d) for d in llm_dirs}
    shared = sorted(set.intersection(*(set(m) for m in methods.values())) & set(human))
    tables = {t: _turn_table(t) for t in shared}
    turns_of = {t: list(df.turn_id) for t, df in tables.items()}

    # 1. pairwise agreement
    rows = []
    for t in shared:
        anns = human[t]
        for a, b in itertools.combinations(anns, 2):
            o, e, k = _kappa(anns[a], anns[b], turns_of[t], rng)
            rows.append(dict(tid=t, source="human-human", a=a, b=b, na=len(anns[a]), nb=len(anns[b]), f1=o, chance=e, kappa=k))
        for name, m in methods.items():
            pred = {x for x, v in m[t].items() if v >= threshold}
            for a in anns:
                o, e, k = _kappa(pred, anns[a], turns_of[t], rng)
                rows.append(dict(tid=t, source=name, a="LLM", b=a, na=len(pred), nb=len(anns[a]), f1=o, chance=e, kappa=k))
    pairs = pd.DataFrame(rows)

    hh = pairs[pairs.source == "human-human"]
    paired = []
    for name in methods:
        for r in pairs[pairs.source == name].itertuples():
            other = hh[(hh.tid == r.tid) & ((hh.a == r.b) | (hh.b == r.b))].kappa.mean()
            paired.append(dict(source=name, tid=r.tid, annotator=r.b, diff=r.kappa - other))
    paired = pd.DataFrame(paired)

    summary = []
    for src, g in pairs.groupby("source"):
        row = dict(source=src, pairs=len(g), mean_kappa=g.kappa.mean(), mean_f1=g.f1.mean(),
                   mean_count=g.na.mean() if src != "human-human" else np.nan)
        if src != "human-human":
            p = paired[paired.source == src]
            m, lo, hi = _boot_mean(p.groupby("tid")["diff"].mean())
            row.update(diff_vs_human=m, diff_lo=lo, diff_hi=hi, annotators_at_least_as_close=f"{(p['diff'] >= 0).sum()}/{len(p)}")
        summary.append(row)
    summary = pd.DataFrame(summary)

    # 2. timing
    timing = []
    sources = {"human (pooled)": {t: [x for s in human[t].values() for x in s] for t in shared}}
    for name, m in methods.items():
        sources[name] = {t: [x for x, v in m[t].items() if v >= threshold] for t in shared}
    for src, bs in sources.items():
        per_t = {}
        for t in shared:
            df = tables[t]
            idx = dict(zip(df.turn_id, df.index))
            vals = [df.gap_pct[idx[b]] for b in bs[t] if b in idx and idx[b] > 0]
            if vals:
                per_t[t] = np.mean(vals)
        m, lo, hi = _boot_mean(pd.Series(per_t))
        timing.append(dict(source=src, gap_percentile=m, lo=lo, hi=hi))
    timing = pd.DataFrame(timing)

    # 3. boundary types
    types = []
    for name, m in methods.items():
        for t in shared:
            df = tables[t]
            idx = dict(zip(df.turn_id, df.index))
            pos = {x: i for i, x in enumerate(turns_of[t])}
            L = {x for x, v in m[t].items() if v >= threshold and x in pos}
            H = {x for s in human[t].values() for x in s if x in pos}

            def near(x, S):
                return any(abs(pos[x] - pos[y]) <= TOL for y in S)

            for x in H | L:
                if x not in idx:
                    continue
                cat = "both" if (x in H and near(x, L)) or (x in L and near(x, H)) else ("human only" if x in H else "LLM only")
                types.append(dict(source=name, tid=t, turn=x, type=cat, words=df.words[idx[x]],
                                  question=bool(df.question[idx[x]]),
                                  n_annotators=sum(x in s for s in human[t].values())))
    types = pd.DataFrame(types)
    long_cut = 30  # words
    long_recall = []
    for name, g in types.groupby("source"):
        h = g[g.type != "LLM only"]
        h = h[h.n_annotators > 0]
        for label, sub in [("all human boundaries", h), (f"human boundaries on turns > {long_cut} words", h[h.words > long_cut])]:
            long_recall.append(dict(source=name, subset=label, n=len(sub), recall=(sub.type == "both").mean()))
    type_summary = (types.groupby(["source", "type"])
                    .agg(n=("turn", "size"), median_words=("words", "median"), question=("question", "mean"))
                    .reset_index())
    return dict(pairs=pairs, summary=summary, timing=timing, types=type_summary,
                long_recall=pd.DataFrame(long_recall), transcripts=pd.DataFrame({"tid": shared}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="+", required=True, help="one or more LLM output folders")
    ap.add_argument("--threshold", type=float, default=metrics.DEFAULT_THRESHOLD)
    ap.add_argument("--out", default=None, help="folder to write CSV tables")
    args = ap.parse_args()
    res = run([Path(d) for d in args.llm], args.threshold)
    pd.set_option("display.width", 160)
    print(f"{len(res['transcripts'])} transcripts with output from every method\n")
    for key in ["summary", "timing", "types", "long_recall"]:
        print(f"== {key}\n{res[key].round(3).to_string(index=False)}\n")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for key, df in res.items():
            df.to_csv(out / f"validate_{key}.csv", index=False)


if __name__ == "__main__":
    main()
