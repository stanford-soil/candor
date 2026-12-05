"""Load CANDOR transcripts and topic-boundary annotations.

CANDOR transcripts and annotations are not stored in this (public) repository.
Point CANDOR_DATA_DIR at a local copy laid out as:

    $CANDOR_DATA_DIR/
        transcripts/<transcript_id>/transcript_backbiter_transformed_noLine1.csv
        annotations/dense_subset1.csv
        annotations/dense_subset2.csv
        foote/<foote output files>            (optional, for the embedding baseline)

The transcripts and annotation files are on the SANLab Google Drive
(SANLab/Experiments/CANDOR and SANLab/Experiments/Conversation-Structure).
"""

from __future__ import annotations

import ast
import math
import os
import re
from pathlib import Path

import pandas as pd

TRANSCRIPT_FILE = "transcript_backbiter_transformed_noLine1.csv"


def data_dir() -> Path:
    d = os.environ.get("CANDOR_DATA_DIR")
    if not d:
        raise RuntimeError("Set CANDOR_DATA_DIR to the local CANDOR data folder (see data.py).")
    return Path(d)


def load_transcript(transcript_id: str, root: Path | None = None) -> pd.DataFrame:
    """One row per turn: turn_id, speaker, utterance (plus timing columns)."""
    root = root or data_dir()
    df = pd.read_csv(root / "transcripts" / transcript_id / TRANSCRIPT_FILE)
    return df[["turn_id", "speaker", "start", "stop", "utterance"]]


def _split_turn(text: str, n_parts: int) -> list[str]:
    """Split a turn's text at sentence ends into about n_parts chunks of similar length."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    if n_parts <= 1 or len(sentences) <= 1:
        return [text]
    target = math.ceil(sum(len(s.split()) for s in sentences) / n_parts)
    parts, chunk, count = [], [], 0
    for s in sentences:
        wc = len(s.split())
        if chunk and count + wc > target:
            parts.append(" ".join(chunk))
            chunk, count = [s], wc
        else:
            chunk.append(s)
            count += wc
    if chunk:
        parts.append(" ".join(chunk))
    return parts


def format_transcript(turns: pd.DataFrame, segment_seconds: float | None = None) -> str:
    """Render turns as '[turn_id] Speaker A: utterance', with speakers anonymized.

    With segment_seconds, turns longer than that are split at sentence ends into
    parts labeled '[turn_id.1]', '[turn_id.2]', ..., so that a topic change inside
    a long turn can be located. Shorter turns keep a plain '[turn_id]' label.
    """
    labels = {}
    lines = []
    for row in turns.itertuples(index=False):
        if row.speaker not in labels:
            labels[row.speaker] = "AB"[len(labels)] if len(labels) < 2 else f"S{len(labels)}"
        text = " ".join(str(row.utterance).split())
        speaker = f"Speaker {labels[row.speaker]}"
        n_parts = 1
        if segment_seconds:
            n_parts = max(1, math.ceil((row.stop - row.start) / segment_seconds))
        parts = _split_turn(text, n_parts)
        if len(parts) == 1:
            lines.append(f"[{row.turn_id}] {speaker}: {text}")
        else:
            for k, part in enumerate(parts, start=1):
                lines.append(f"[{row.turn_id}.{k}] {speaker}: {part}")
    return "\n".join(lines)


def _annotator_id(raw) -> str:
    """participent_id is stored as a stringified list like "[False, '6702f8...', None]"."""
    try:
        parts = ast.literal_eval(raw) if isinstance(raw, str) else raw
        return str(parts[1])
    except (ValueError, SyntaxError, IndexError, TypeError):
        return str(raw)


def load_human_annotations(paths: list[Path] | None = None, keep_text: bool = False) -> pd.DataFrame:
    """Human topic boundaries as recorded by the annotation interface.

    Note: turn_id here is the interface's numbering, not the transcript's.
    Use load_aligned_annotations() for anything that compares against transcripts.
    """
    if paths is None:
        ann = data_dir() / "annotations"
        paths = sorted(ann.glob("dense_subset*.csv"))
        paths = [p for p in paths if "processed" not in p.name]
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"participent_id": "annotator", "currentUtterance": "utterance"})
    df["annotator"] = df["annotator"].apply(_annotator_id)
    df["turn_id"] = df["turn_id"].astype(int)
    # An annotator who re-labels a turn keeps only their latest label.
    df = df.sort_values("time").drop_duplicates(["transcript_id", "annotator", "turn_id"], keep="last")
    cols = ["transcript_id", "annotator", "turn_id", "previous_topic", "new_topic"]
    return df[cols + (["utterance"] if keep_text else [])]


def _norm(s) -> str:
    return " ".join(str(s).lower().split())


def align_to_transcript(ann: pd.DataFrame, turns: pd.DataFrame, min_similarity: float = 0.8) -> pd.DataFrame:
    """Re-key annotations to the transcript's turn_ids by matching utterance text.

    The annotation interface numbered turns differently from
    transcript_backbiter_transformed_noLine1.csv (the gap grows over a
    conversation), so annotation turn_ids cannot be used directly. Each annotated
    utterance is mapped to the transcript turn whose text matches best. Matches
    below `min_similarity`, and very short utterances that could match many turns,
    are dropped.
    """
    import difflib

    texts = [_norm(u)[:120] for u in turns["utterance"].fillna("")]
    ids = turns["turn_id"].astype(int).tolist()
    rows = []
    for r in ann.itertuples(index=False):
        q = _norm(r.utterance)[:120]
        if len(q.split()) < 3:
            continue
        sims = [difflib.SequenceMatcher(None, q, t).ratio() for t in texts]
        best = max(range(len(sims)), key=sims.__getitem__)
        if sims[best] >= min_similarity:
            d = r._asdict()
            d["turn_id"] = ids[best]
            d["match_similarity"] = sims[best]
            rows.append(d)
    return pd.DataFrame(rows, columns=list(ann.columns) + ["match_similarity"])


def load_aligned_annotations(root: Path | None = None) -> pd.DataFrame:
    """Human boundaries keyed to transcript turn_ids, for transcripts available locally."""
    root = root or data_dir()
    raw = load_human_annotations(sorted((root / "annotations").glob("dense_subset*.csv")), keep_text=True)
    out = []
    for tid, g in raw.groupby("transcript_id"):
        try:
            turns = load_transcript(tid, root)
        except FileNotFoundError:
            continue
        out.append(align_to_transcript(g, turns))
    df = pd.concat(out, ignore_index=True)
    return df.drop_duplicates(["transcript_id", "annotator", "turn_id"])


def boundaries_by_annotator(df: pd.DataFrame) -> dict[str, dict[str, set[int]]]:
    """{transcript_id: {annotator: {turn_ids}}}"""
    out: dict[str, dict[str, set[int]]] = {}
    for (tid, ann), g in df.groupby(["transcript_id", "annotator"]):
        out.setdefault(tid, {})[ann] = set(g["turn_id"].astype(int))
    return out
