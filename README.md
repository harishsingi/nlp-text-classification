# NLP Text Classification

Topic and sentiment classification for social-media style customer
posts: a dependency-light TF-IDF + Naive Bayes runner that trains,
evaluates, explains and drift-checks locally, plus a BERT fine-tuning
sketch for the production path, all behind a validation and quarantine
gate.

Built from hands-on NLP work classifying customer posts by topic and
sentiment for social media analytics, where the useful output was never
just a label: it was a label a support or product team could trust,
with a confidence, a reason, and a route to human review when the
model was unsure.

## Pipeline at a glance

```
synthetic posts -> validation -> quarantine (with reasons)
train split -> TF-IDF (uni+bigrams) -> topic NB model + sentiment NB model
test split -> accuracy / per-label P-R-F1 -> topic-distribution PSI drift
new post -> topic + sentiment + confidence + top tokens -> needs_review if low confidence
```

## What it does

- **Two models, not one** — topic and sentiment are trained separately,
  because a billing post can be negative, neutral or (occasionally)
  positive; a joint label would hide that.
- **TF-IDF + Naive Bayes, stdlib only** — unigram+bigram TF-IDF features
  and a multinomial-style Naive Bayes classifier with per-token
  explanations (tokens that most separate the winner from its rival).
- **Evaluation that can be checked** — deterministic stratified-style
  split, accuracy and per-label precision / recall / F1 for both models.
- **Validation and quarantine** — empty, too-short, duplicate-id and
  unknown-label rows are quarantined with reasons; a quarantine-rate
  gate from config can fail the run.
- **Low-confidence routing** — predictions below the config confidence
  threshold are flagged `needs_review` rather than shipped as certain.
- **Drift monitoring** — PSI on the topic distribution between train
  and test (or any two windows), with warn / alert thresholds.
- **BERT path, honestly labelled** — `bert_sketch.py` documents the
  transformer fine-tuning approach (WordPiece, 128 tokens, two heads on
  [CLS], class-weighted loss, early stopping on macro-F1) and imports
  its heavy dependencies only when actually called.

## Quick start

```bash
pip install -e .
python -m nlp_text_classification evaluate
python -m nlp_text_classification classify --text "My invoice was charged twice and the billing total is wrong"
pytest -q
```

## Layout

```
config/classifier.json           labels, confidence + quarantine gates, drift thresholds
examples/posts.json              tiny illustration incl. quarantined rows
src/nlp_text_classification/
  config.py                      typed config loading
  tokenize.py                    tokeniser + TF-IDF vectoriser
  validation.py                  post validation and quarantine
  model.py                       Naive Bayes with explanations
  data.py                        deterministic synthetic posts
  evaluation.py                  split + accuracy / P-R-F1
  drift.py                       PSI topic-distribution drift
  bert_sketch.py                 optional BERT fine-tuning path
  pipeline.py                    validate -> train -> evaluate -> drift
  cli.py                         evaluate / classify entry point
tests/                           pytest suite (11 tests)
docs/design.md                   contract, guardrails, stated limits
```

## Design choices

- **A label without a confidence is half an answer.** Every prediction
  ships a confidence and a review flag.
- **Explain with the model's own evidence.** Top tokens come from the
  classifier's log-probabilities, not a post-hoc story.
- **No silent drops.** Quarantined rows are counted, reasoned, and gated.
- **Baseline first, transformer second.** The interpretable baseline
  sets the bar the BERT path has to beat on the same report.

Synthetic data only. No real posts, credentials, or proprietary code.
