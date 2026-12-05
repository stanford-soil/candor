"""Annotate CANDOR transcripts for topic boundaries with an LLM.

Usage:
    export CANDOR_DATA_DIR=/path/to/candor-data
    export ANTHROPIC_API_KEY=...
    python annotate_llm.py --split dev --limit 5

Outputs one JSON file per transcript to
    outputs/llm/<model>/<prompt name>/<transcript_id>.json
and skips transcripts that already have an output, so runs can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from data import boundaries_by_annotator, format_transcript, load_aligned_annotations, load_transcript
from splits import transcripts_in

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
HERE = Path(__file__).parent


def parse_response(text: str, valid_turns: set[int]) -> list[dict]:
    """Pull the JSON list out of the model's reply and drop turn_ids not in the transcript."""
    match = re.search(r"\[.*\]", text, flags=re.S)
    if not match:
        raise ValueError("No JSON list found in model response")
    items = json.loads(match.group(0))
    out = []
    for it in items:
        try:
            tid = int(it["turn_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if tid in valid_turns:
            entry = {"turn_id": tid, "new_topic": it.get("new_topic", "")}
            if "confidence" in it:
                try:
                    entry["confidence"] = min(1.0, max(0.0, float(it["confidence"])))
                except (TypeError, ValueError):
                    pass
            if "previous_topic" in it:
                entry["previous_topic"] = it["previous_topic"]
            out.append(entry)
    return out


def call_model(prompt: str, model: str, temperature: float) -> str:
    import anthropic  # imported here so the rest of the module works without the SDK

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=4096,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in msg.content if block.type == "text")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=str(HERE / "prompts" / "topic_boundaries_v2_graded.txt"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None, help="annotate only the first N transcripts")
    ap.add_argument("--transcripts", nargs="*", help="specific transcript ids (default: human-annotated transcripts in --split)")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = ap.parse_args()

    template = Path(args.prompt).read_text()
    out_dir = HERE / "outputs" / "llm" / args.model / Path(args.prompt).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = args.transcripts or transcripts_in(args.split, boundaries_by_annotator(load_aligned_annotations()))
    if args.limit:
        ids = ids[: args.limit]

    for tid in ids:
        out_path = out_dir / f"{tid}.json"
        if out_path.exists():
            continue
        turns = load_transcript(tid)
        prompt = template.replace("{transcript}", format_transcript(turns))
        raw = call_model(prompt, args.model, args.temperature)
        boundaries = parse_response(raw, set(turns["turn_id"].astype(int)))
        out_path.write_text(json.dumps({
            "transcript_id": tid,
            "model": args.model,
            "prompt": Path(args.prompt).name,
            "temperature": args.temperature,
            "boundaries": boundaries,
            "raw_response": raw,
        }, indent=2))
        print(f"{tid}: {len(boundaries)} boundaries")


if __name__ == "__main__":
    main()
