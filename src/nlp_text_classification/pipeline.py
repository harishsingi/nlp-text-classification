from .data import generate
from .validation import validate
from .model import NaiveBayesClassifier
from .evaluation import split, metrics
from .drift import psi, distribution, drift_status
def run(cfg, rows=None):
    rows = rows if rows is not None else generate(seed=cfg.seed)
    good,bad = validate(rows, cfg)
    rate = len(bad)/len(rows) if rows else 0.0
    if rate > cfg.max_quarantine_rate:
        raise ValueError(f"quarantine rate {rate:.2f} exceeds gate {cfg.max_quarantine_rate}")
    train,test = split(good, cfg.test_fraction, seed=cfg.seed)
    topic_model=NaiveBayesClassifier().fit([r["text"] for r in train],[r["topic"] for r in train])
    sent_model=NaiveBayesClassifier().fit([r["text"] for r in train],[r["sentiment"] for r in train])
    topic_pred=[topic_model.predict_one(r["text"])["label"] for r in test]
    sent_pred=[sent_model.predict_one(r["text"])["label"] for r in test]
    report={
      "rows":len(rows),"valid":len(good),"quarantined":len(bad),
      "quarantine_reasons": sorted({reason for q in bad for reason in q["reasons"]}),
      "topic_metrics": metrics([r["topic"] for r in test], topic_pred, list(cfg.topics)),
      "sentiment_metrics": metrics([r["sentiment"] for r in test], sent_pred, list(cfg.sentiments)),
      "topic_drift_psi": psi(distribution([r["topic"] for r in train]), distribution([r["topic"] for r in test])),
    }
    report["topic_drift_status"]=drift_status(report["topic_drift_psi"], cfg)
    return {"report":report,"topic_model":topic_model,"sentiment_model":sent_model}
def classify(topic_model, sent_model, text, cfg):
    t=topic_model.predict_one(text); s=sent_model.predict_one(text)
    low = t["confidence"] < cfg.min_confidence or s["confidence"] < cfg.min_confidence
    return {"text":text,"topic":t,"sentiment":s,"needs_review":bool(low)}
