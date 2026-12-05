# LLM topic-boundary annotation

This folder holds an LLM-based annotator for topic transitions in CANDOR conversations, and an evaluation that compares it with the other ways we have found topic boundaries. Every method is scored against held-out human annotations.

## Methods compared

| Method | Source |
|---|---|
| Human ceiling | Each other human annotator of the same transcript (transcripts with 2+ annotators) |
| LLM | `annotate_llm.py` with a prompt from `prompts/` |
| Foote novelty | Embedding-based boundaries from `analysis-full/scripts/1-calculate-foote-novelty.ipynb` (mapping to turns still to do, see `evaluate.load_foote`) |
| Random | Same number of boundaries as the reference, placed at random |

The prompt in `prompts/topic_boundaries_v1.txt` follows the instructions human annotators saw in `experiment1`, so the LLM and the humans do the same task.

## Metrics

- Boundary precision, recall and F1, counting a predicted boundary as a hit if it is within `--tolerance` turns of a human boundary (one-to-one matching).
- Pk and WindowDiff (lower is better).

## Data

CANDOR transcripts and the annotations are not stored in this public repository. Do not commit them. `outputs/` is gitignored because LLM outputs quote transcript text.

Set `CANDOR_DATA_DIR` to a local folder laid out as described in `data.py`. The files are on the SANLab Google Drive:

- Transcripts: `SANLab/Experiments/CANDOR/transcripts/raw/<transcript_id>/transcript_backbiter_transformed_noLine1.csv`
- Dense-subset annotations: `dense_subset1.csv`, `dense_subset2.csv`
- Foote outputs: `Conversation-Structure/.../full-sample/*_foote_*_kernel_full_sample_tile_4_turn_split_sentences.csv`

## Running

```sh
pip install anthropic pandas pytest
export CANDOR_DATA_DIR=/path/to/candor-data
export ANTHROPIC_API_KEY=...

# small pilot first
python annotate_llm.py --limit 5
python evaluate.py --llm outputs/llm/claude-sonnet-5-5/topic_boundaries_v1

pytest tests
```

To try a new prompt, add `prompts/topic_boundaries_v2.txt` (keep the `{transcript}` placeholder) and pass `--prompt`. Each prompt and model writes to its own output folder, so versions can be compared side by side with `evaluate.py --llm folder1 folder2`.

## Open decisions

- Which transcripts to hold out for prompt development and which to keep for the final comparison.
- Tolerance window (±1 turn is the default).
- Which Foote kernel and threshold to use as the embedding baseline.
