from nlp_text_classification.config import Config
from nlp_text_classification.tokenize import tokens, TfidfVectorizer
from nlp_text_classification.validation import validate
from nlp_text_classification.data import generate
from nlp_text_classification.pipeline import run, classify
from nlp_text_classification.drift import psi, distribution
from nlp_text_classification.bert_sketch import build_bert_classifier
import pytest
CFG=Config(topics=("billing","delivery","account_access","product_feedback","feature_request"), sentiments=("negative","neutral","positive"))
def test_tokens_strips_stopwords():
    assert tokens("The invoice was charged") == ["invoice","charged"]
def test_tfidf_normalised():
    v=TfidfVectorizer().fit(["invoice charged twice","package delivery late"])
    vec=v.transform_one("invoice charged")
    assert abs(sum(x*x for x in vec.values())-1.0) < 1e-6
def test_validation_quarantines_bad_rows():
    rows=[{"post_id":"a","text":"invoice charged twice billing","topic":"billing","sentiment":"negative"},{"post_id":"a","text":"duplicate id row here","topic":"billing","sentiment":"neutral"},{"post_id":"b","text":"","topic":"billing","sentiment":"neutral"},{"post_id":"c","text":"ok","topic":"delivery","sentiment":"neutral"},{"post_id":"d","text":"some valid text here","topic":"nope","sentiment":"neutral"}]
    good,bad=validate(rows,CFG); assert len(good)==1 and len(bad)==4
def test_generate_deterministic():
    assert generate(seed=7)==generate(seed=7) and len(generate())>=100
def test_pipeline_accuracy():
    r=run(CFG)["report"]
    assert r["topic_metrics"]["accuracy"]>=0.8 and r["sentiment_metrics"]["accuracy"]>=0.8
def test_classify_billing_negative():
    res=run(CFG); out=classify(res["topic_model"],res["sentiment_model"],"My invoice was charged twice and the billing total is wrong",CFG)
    assert out["topic"]["label"]=="billing" and out["sentiment"]["label"]=="negative" and out["topic"]["top_tokens"]
def test_classify_delivery():
    res=run(CFG); out=classify(res["topic_model"],res["sentiment_model"],"The package arrived late, delivery tracking never updated",CFG)
    assert out["topic"]["label"]=="delivery"
def test_confidence_in_range():
    res=run(CFG); out=classify(res["topic_model"],res["sentiment_model"],"Love the product, excellent quality and easy to use",CFG)
    assert 0 <= out["topic"]["confidence"] <= 1 and out["sentiment"]["label"]=="positive"
def test_psi_zero_for_same_distribution():
    d=distribution(["a","a","b"]); assert psi(d,d)==0.0
def test_bert_sketch_needs_optional_deps_or_builds_spec():
    try:
        spec=build_bert_classifier(CFG.topics, CFG.sentiments); assert spec["heads"]==["topic","sentiment"]
    except RuntimeError as e:
        assert "transformers" in str(e)
def test_quarantine_gate():
    bad_cfg=Config(topics=CFG.topics, sentiments=CFG.sentiments, max_quarantine_rate=0.0)
    rows=[{"post_id":"x","text":"","topic":"billing","sentiment":"neutral"}]+generate()[:5]
    with pytest.raises(ValueError): run(bad_cfg, rows=rows)
