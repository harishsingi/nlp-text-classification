# Design

## Two paths, one contract
The local runner (TF-IDF + Naive Bayes, stdlib only) and the BERT
fine-tuning path (`bert_sketch.py`) emit the same outputs: a topic, a
sentiment, a confidence, top contributing tokens, and an evaluation /
drift report. Downstream consumers depend on the contract, not the model.

## Guardrails
- Validation before training or scoring: empty, too-short, duplicate-id
  and unknown-label rows are quarantined with reasons, never silently dropped.
- A quarantine-rate gate from config can fail a run.
- Low-confidence predictions are flagged `needs_review` instead of being
  presented as certain; confidence comes from a softmax over log-scores.
- Explanations are honest to the local model: top tokens are those that
  most separate the winning label from its nearest rival.
- Drift is monitored on the predicted/true topic distribution with PSI,
  with warn/alert thresholds from config.

## Limits, stated plainly
- Naive Bayes is a strong, interpretable baseline, not a transformer:
  it does not model word order beyond bigrams or context beyond the post.
- The synthetic templates are deliberately separable, so local accuracy
  is an upper bound, not a claim about real social data.
- Sentiment templates overlap topics on purpose in a few rows, which is
  why sentiment is modelled separately from topic rather than jointly.

Synthetic data only. No real posts, credentials, or proprietary code.
