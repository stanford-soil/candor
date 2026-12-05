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
    by_turn: dict[int, dict] = {}
    for it in items:
        # turn_id is "57" or, for a part of a segmented long turn, "57.2";
        # a boundary inside a turn is credited to that turn.
        raw_id = str(it.get("turn_id", "")).strip()
        try:
            tid = int(raw_id.split(".")[0])
        except ValueError:
            continue
        if tid not in valid_turns:
            continue
        entry = {"turn_id": tid, "new_topic": it.get("new_topic", "")}
        if "." in raw_id:
            entry["part"] = raw_id
        if "confidence" in it:
            try:
                entry["confidence"] = min(1.0, max(0.0, float(it["confidence"])))
            except (TypeError, ValueError):
                pass
        if "previous_topic" in it:
            entry["previous_topic"] = it["previous_topic"]
        prev = by_turn.get(tid)
        if prev is None or entry.get("confidence", 1.0) > prev.get("confidence", 1.0):
            by_turn[tid] = entry
    return [by_turn[t] for t in sorted(by_turn)]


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
    ap.add_argument("--prompt", default=str(HERE / "prompts" / "topic_boundaries.txt"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None, help="annotate only the first N transcripts")
    ap.add_argument("--transcripts", nargs="*", help="specific transcript ids (default: human-annotated transcripts in --split)")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--segment-seconds", type=float, default=30.0,
                    help="split turns longer than this many seconds into labeled parts (0 to turn off)")
    ap.add_argument("--render-only", action="store_true",
                    help="write the filled-in prompts to outputs/prompts/ instead of calling the model")
    ap.add_argument("--ingest", default=None,
                    help="folder of raw model replies named <transcript_id>.txt to parse instead of calling the model")
    args = ap.parse_args()

    template = Path(args.prompt).read_text()
    out_dir = HERE / "outputs" / "llm" / args.model / Path(args.prompt).stem
    prompt_dir = HERE / "outputs" / "prompts" / Path(args.prompt).stem
    (prompt_dir if args.render_only else out_dir).mkdir(parents=True, exist_ok=True)

    ids = args.transcripts or transcripts_in(args.split, boundaries_by_annotator(load_aligned_annotations()))
    if args.limit:
        ids = ids[: args.limit]

    for tid in ids:
        out_path = out_dir / f"{tid}.json"
        if out_path.exists() and not args.render_only:
            continue
        turns = load_transcript(tid)
        prompt = template.replace("{transcript}", format_transcript(turns, args.segment_seconds or None))
        if args.render_only:
            (prompt_dir / f"{tid}.txt").write_text(prompt)
            continue
        if args.ingest:
            raw_path = Path(args.ingest) / f"{tid}.txt"
            if not raw_path.exists():
                continue
            raw = raw_path.read_text()
        else:
            raw = call_model(prompt, args.model, args.temperature)
        boundaries = parse_response(raw, set(turns["turn_id"].astype(int)))
        out_path.write_text(json.dumps({
            "transcript_id": tid,
            "model": args.model,
            "prompt": Path(args.prompt).name,
            "temperature": args.temperature,
            "segment_seconds": args.segment_seconds,
            "source": "ingested" if args.ingest else "api",
            "boundaries": boundaries,
            "raw_response": raw,
        }, indent=2))
        print(f"{tid}: {len(boundaries)} boundaries")


if __name__ == "__main__":
    main()
