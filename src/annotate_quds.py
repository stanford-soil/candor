#!/usr/bin/env python3
"""
Annotate sentences from a CSV ("utterance" column) with the QUD(s) they answer,
using the OpenAI Responses API.

Edit the CONFIG + PROMPT + preprocess() sections below, then run:
    python qud_annotate.py             # real run
    python qud_annotate.py --dry-run   # print first prompts, no API calls

Each run writes results/<timestamp>_<RUN_NAME>/ containing:
    config.json         the CONFIG used
    prompt_template.txt the PROMPT used
    input_preprocessed.csv
    raw_responses.jsonl prompt, raw output, parsed JSON, error per row
    annotations.csv     preprocessed input + `quds` (JSON) + qud_1.. columns
"""
import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

import pandas as pd
from openai import OpenAI

# loads the secret key for the API access
load_dotenv()

# ============================== CONFIG ===================================== #
CONFIG = {
    "run_name": "qud_v1",
    "input_path": "src/dense_subset1_and_subset2_processed.csv",
    "text_column": "utterance",
    "model": "gpt-5.6-luna",              # e.g. gpt-5, gpt-5-pro
    "reasoning_effort": "low",  # minimal | low | medium | high | None
    "max_retries": 3,
    "retry_wait_s": 10,
    "workers": 4,                  # parallel API calls
    "output_dir": "results",
    "prompt_file": "src/qud_prompts/qud_v1.txt",
}


# ============================ PREPROCESSING ================================ #
def strip_whitespace(df, col):
    """Strip leading/trailing whitespace, collapse internal runs, drop empties."""
    df = df.dropna(subset=[col])
    df[col] = df[col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df[df[col] != ""]


def split_sentences(df, col):
    """Split each utterance into sentences at . ! ? (followed by whitespace).
    One output row per sentence; keeps the other columns and adds `sentence_id`."""
    splitter = re.compile(r"(?<=[.!?])\s+")
    df[col] = df[col].map(lambda t: [s for s in splitter.split(t) if s.strip()])
    df = df.explode(col)
    df["sentence_id"] = df.groupby("row_id").cumcount()
    return df


def preprocess(df, col):
    """Edit this list to change the preprocessing; steps run top to bottom."""
    steps = [
        strip_whitespace,
        split_sentences,
        # lambda df, col: df.head(20),   # handy for test runs
    ]
    for step in steps:
        n = len(df)
        df = step(df.copy(), col)
        print(f"[preprocess] {getattr(step, '__name__', 'lambda')}: {n} -> {len(df)} rows")
    return df.reset_index(drop=True)


# ============================== API + PARSING ============================== #
def get_gpt_response(prompt, model_name, reasoning_effort=None, max_retries=3, retry_wait_s=10):
    """Return (response_text, error)."""
    client = OpenAI()
    err = None
    for i in range(max_retries):
        try:
            kwargs = dict(model=model_name, input=prompt)
            if reasoning_effort:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            return client.responses.create(**kwargs).output_text, None
        except Exception as e:  # noqa: BLE001
            err = str(e)
            print(f"Attempt {i + 1} failed: {e}")
            time.sleep(retry_wait_s)
    return None, f"Unable to get response after {max_retries} attempts: {err}"


def parse_json(text):
    if text is None:
        return None, "no response"
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    for candidate in (t, (re.search(r"\{.*\}", t, re.DOTALL) or [None])[0]):
        if candidate:
            try:
                return json.loads(candidate), None
            except json.JSONDecodeError:
                pass
    return None, "JSON parse error"


def fill_prompt(template, row):
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(row[m.group(1)]), template)


# ================================= MAIN ==================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prompt-file", default="src/qud_prompts/qud_v1.txt",
                help="path to a .txt prompt template (overrides CONFIG['prompt_file'])")
    ap.add_argument("--n",  type=int, default=1,
                help="number of utterances to score)")
    args = ap.parse_args()
    cfg, col = CONFIG, CONFIG["text_column"]
    if args.prompt_file:
        cfg["prompt_file"] = args.prompt_file     # so the saved config.json records the override
    PROMPT = Path(cfg["prompt_file"]).read_text(encoding="utf-8")

    df = pd.read_csv(cfg["input_path"])[:args.n]
    df.insert(0, "row_id", range(len(df)))
    df = preprocess(df, col)

    missing = set(re.findall(r"\{\{(\w+)\}\}", PROMPT)) - set(df.columns)
    if missing:
        raise SystemExit(f"Prompt uses columns not in the data: {sorted(missing)}")

    if args.dry_run:
        for _, row in df.head(3).iterrows():
            print("-" * 70 + "\n" + fill_prompt(PROMPT, row))
        print(f"\n[dry-run] {len(df)} rows would be annotated.")
        return

    run_dir = Path(cfg["output_dir"]) / f"{datetime.now():%Y%m%d_%H%M}_{cfg['run_name']}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (run_dir / "prompt_template.txt").write_text(PROMPT)
    df.to_csv(run_dir / "input_preprocessed.csv", index=False)

    def work(i, row):
        prompt = fill_prompt(PROMPT, row)
        text, err = get_gpt_response(prompt, cfg["model"], cfg["reasoning_effort"],
                                     cfg["max_retries"], cfg["retry_wait_s"])
        parsed, perr = parse_json(text)
        return {"idx": i, "prompt": prompt, "response": text, "parsed": parsed,
                "error": err or perr}

    results, lock = {}, threading.Lock()
    with ThreadPoolExecutor(cfg["workers"]) as ex, \
            open(run_dir / "raw_responses.jsonl", "w", encoding="utf-8") as fout:
        futs = [ex.submit(work, i, row) for i, row in df.iterrows()]
        for n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                results[rec["idx"]] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if n % 10 == 0 or n == len(futs):
                print(f"[run] {n}/{len(futs)}")

    quds = [((results[i]["parsed"] or {}).get("quds") or []) for i in df.index]
    out = df.copy()
    out["quds"] = [json.dumps(q, ensure_ascii=False) for q in quds]
    for k in range(max((len(q) for q in quds), default=0)):
        out[f"qud_{k + 1}"] = [q[k].get("question") if k < len(q) else None for q in quds]
    out["error"] = [results[i]["error"] for i in df.index]
    out.to_csv(run_dir / "annotations.csv", index=False)
    print(f"[done] {run_dir / 'annotations.csv'} ({out['error'].notna().sum()} errors)")


if __name__ == "__main__":
    main()