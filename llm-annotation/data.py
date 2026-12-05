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
import os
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


def format_transcript(turns: pd.DataFrame) -> str:
    """Render turns as '[turn_id] Speaker A: utterance', with speakers anonymized."""
    labels = {}
    lines = []
    for row in turns.itertuples(index=False):
        if row.speaker not in labels:
            labels[row.speaker] = "AB"[len(labels)] if len(labels) < 2 else f"S{len(labels)}"
        text = " ".join(str(row.utterance).split())
        lines.append(f"[{row.turn_id}] Speaker {labels[row.speaker]}: {text}")
    return "\n".join(lines)


def _annotator_id(raw) -> str:
    """participent_id is stored as a stringified list like "[False, '6702f8...', None]"."""
    try:
        parts = ast.literal_eval(raw) if isinstance(raw, str) else raw
        return str(parts[1])
    except (ValueError, SyntaxError, IndexError, TypeError):
        return str(raw)


def load_human_annotations(paths: list[Path] | None = None) -> pd.DataFrame:
    """Human topic boundaries: one row per (transcript_id, annotator, turn_id)."""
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
    return df[["transcript_id", "annotator", "turn_id", "previous_topic", "new_topic"]]


def boundaries_by_annotator(df: pd.DataFrame) -> dict[str, dict[str, set[int]]]:
    """{transcript_id: {annotator: {turn_ids}}}"""
    out: dict[str, dict[str, set[int]]] = {}
    for (tid, ann), g in df.groupby(["transcript_id", "annotator"]):
        out.setdefault(tid, {})[ann] = set(g["turn_id"].astype(int))
    return out
