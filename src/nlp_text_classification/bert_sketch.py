"""Optional BERT fine-tuning sketch.

This is the production path this portfolio project is a clean-room
recreation of: a transformer encoder fine-tuned for topic and sentiment.
It is NOT required to run the local demo, and it imports transformers /
torch only inside the function, so the stdlib runner works without them.

Approach, in words:
  1. Tokenise with the model's WordPiece tokenizer, truncate at 128 tokens.
  2. Two classification heads (topic, sentiment) on the [CLS] embedding.
  3. Train with class-weighted cross-entropy, stratified split, early
     stopping on macro-F1, and a frozen lower half for the first epoch.
  4. Export the same evaluation + drift report the local runner emits,
     so the two paths are comparable and interchangeable downstream.
"""
def build_bert_classifier(topic_labels, sentiment_labels, model_name="bert-base-uncased"):
    try:
        from transformers import AutoModel  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("BERT path needs transformers and torch; the stdlib runner does not") from exc
    return {"model_name": model_name, "topic_labels": list(topic_labels), "sentiment_labels": list(sentiment_labels), "max_length": 128, "heads": ["topic","sentiment"]}
