# LLM topic-boundary annotation

This folder holds an LLM-based annotator for topic transitions in CANDOR conversations, and an evaluation that compares it with the other ways we have found topic boundaries.

The target is the latent construct, where conversations actually change topic. Each human annotator is a noisy measurement of it: annotators broadly agree on where shifts happen but differ in how many they mark (from 1 to 94 per conversation in `dense_subset1`). Methods therefore give a graded score per turn, and the main metrics do not depend on how many boundaries a method marks.

## Methods compared

| Method | Source |
|---|---|
| Humans (leave-one-out) | Share of the other annotators who marked each turn (transcripts with 2+ annotators) |
| LLM | `annotate_llm.py` with a prompt from `prompts/`; `topic_boundaries_v2_graded.txt` returns a confidence per boundary |
| Foote novelty | Embedding-based boundaries from `analysis-full/scripts/1-calculate-foote-novelty.ipynb` (mapping to turns still to do, see `evaluate.load_foote`) |
| Random | Uniform random scores |

The prompt in `prompts/topic_boundaries_v1.txt` follows the instructions human annotators saw in `experiment1`, so the LLM and the humans do the same task.

## Metrics

Each human annotator is held out in turn as the reference.

- AUC: how well the graded score separates turns the held-out annotator marked (within `--tolerance` turns) from turns they did not. 0.5 is chance.
- Count-matched F1: the method's top-k turns, where k is the held-out annotator's own count, scored by boundary F1 with tolerance.
- Boundary F1 at a 0.5 threshold, Pk, and WindowDiff, for comparison with the segmentation literature.

Results average over references within a transcript, then over transcripts.

## Turn alignment

The annotation interface numbered turns differently from `transcript_backbiter_transformed_noLine1.csv`, and the gap grows over a conversation (1 turn early on, often 20+ later). `data.load_aligned_annotations()` re-keys each annotation to the transcript turn whose text matches best. In `dense_subset1`, 97% of annotated utterances match a turn with similarity of 0.8 or more; the rest, and utterances under three words, are dropped. Do not compare annotation `turn_id`s with transcript `turn_id`s directly.

## Splits

`splits.py` assigns each transcript to dev or test by a hash of its id. Tune prompts on dev and report test once at the end.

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
python annotate_llm.py --split dev --limit 5
python evaluate.py --split dev --llm outputs/llm/claude-sonnet-5-5/topic_boundaries_v2_graded

pytest tests
```

To try a new prompt, add `prompts/topic_boundaries_v2.txt` (keep the `{transcript}` placeholder) and pass `--prompt`. Each prompt and model writes to its own output folder, so versions can be compared side by side with `evaluate.py --llm folder1 folder2`.

## Current numbers (dense_subset1, 14 transcripts with 2+ annotators, all splits, ±1 turn)

| Method | AUC | Count-matched F1 |
|---|---|---|
| Humans (leave-one-out) | 0.64 | 0.38 |
| Random | 0.50 | 0.19 |

Most of these transcripts have only two annotators, so the leave-one-out human score is a single other person's binary marks and understates how predictable the latent boundaries are. `dense_subset2` should add annotators per transcript.

## Open decisions

- Tolerance window (±1 turn is the default).
- Which Foote kernel and threshold to use as the embedding baseline.
