import json
from dataclasses import dataclass
from pathlib import Path
@dataclass(frozen=True)
class Config:
    topics: tuple
    sentiments: tuple
    min_confidence: float = 0.35
    max_quarantine_rate: float = 0.25
    test_fraction: float = 0.25
    drift_psi_warn: float = 0.1
    drift_psi_alert: float = 0.25
    seed: int = 42
    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(topics=tuple(d["topics"]), sentiments=tuple(d["sentiments"]),
            min_confidence=float(d.get("min_confidence",0.35)),
            max_quarantine_rate=float(d.get("max_quarantine_rate",0.25)),
            test_fraction=float(d.get("test_fraction",0.25)),
            drift_psi_warn=float(d.get("drift_psi_warn",0.1)),
            drift_psi_alert=float(d.get("drift_psi_alert",0.25)),
            seed=int(d.get("seed",42)))
