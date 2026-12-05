"""Fixed dev/test split over transcripts.

Assignment is a hash of the transcript id, so it is stable, needs no stored
file, and does not change when new transcripts are added. Tune prompts on
"dev"; report final numbers on "test" once, at the end.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

TEST_SHARE = 0.5


def split_of(transcript_id: str) -> str:
    h = int(hashlib.sha256(transcript_id.encode()).hexdigest(), 16)
    return "test" if (h % 1000) / 1000 < TEST_SHARE else "dev"


def transcripts_in(split: str, transcript_ids: Iterable[str]) -> list[str]:
    ids = sorted(transcript_ids)
    return ids if split == "all" else [t for t in ids if split_of(t) == split]
