import argparse, json, sys
from pathlib import Path
from .config import Config
from .pipeline import run, classify
def default_config():
    p=Path(__file__).resolve().parents[2]/"config"/"classifier.json"
    return Config.load(p) if p.exists() else Config(topics=("billing","delivery","account_access","product_feedback","feature_request"), sentiments=("negative","neutral","positive"))
def main(argv=None):
    ap=argparse.ArgumentParser(prog="nlp_text_classification")
    sub=ap.add_subparsers(dest="cmd", required=True)
    e=sub.add_parser("evaluate"); e.add_argument("--config")
    c=sub.add_parser("classify"); c.add_argument("--config"); c.add_argument("--text", required=True)
    args=ap.parse_args(argv)
    cfg=Config.load(args.config) if getattr(args,"config",None) else default_config()
    result=run(cfg)
    if args.cmd=="evaluate":
        print(json.dumps(result["report"], indent=2)); return 0
    out=classify(result["topic_model"], result["sentiment_model"], args.text, cfg)
    print(json.dumps(out, indent=2)); return 0
if __name__=="__main__": sys.exit(main())
