import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from annotate_llm import parse_response  # noqa: E402
from data import format_transcript  # noqa: E402


def test_parts_are_credited_to_their_turn_with_max_confidence():
    reply = '[{"turn_id": "5", "confidence": 0.3}, {"turn_id": "7.2", "confidence": 0.8, "new_topic": "work"},' \
            ' {"turn_id": "7.1", "confidence": 0.4}, {"turn_id": "99", "confidence": 1}]'
    out = parse_response(reply, {5, 6, 7})
    assert [b["turn_id"] for b in out] == [5, 7]
    assert out[1]["confidence"] == 0.8 and out[1]["part"] == "7.2"


def test_long_turns_are_split_into_labeled_parts():
    turns = pd.DataFrame({
        "turn_id": [1, 2], "speaker": ["x", "y"], "start": [0.0, 5.0], "stop": [4.0, 75.0],
        "utterance": ["Hi there.", "One thing. Two things here. Three. Four more words now. Five."],
    })
    text = format_transcript(turns, segment_seconds=30)
    assert text.splitlines()[0] == "[1] Speaker A: Hi there."
    assert all(line.startswith("[2.") for line in text.splitlines()[1:])
    assert len(text.splitlines()) >= 1 + 2
    assert format_transcript(turns).count("\n") == 1
