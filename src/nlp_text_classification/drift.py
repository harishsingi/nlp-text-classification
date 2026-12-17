import math
def psi(expected, actual, eps=1e-4):
    total=0.0
    for k in set(expected)|set(actual):
        e=max(expected.get(k,0.0),eps); a=max(actual.get(k,0.0),eps)
        total+=(a-e)*math.log(a/e)
    return round(total,4)
def distribution(labels):
    from collections import Counter
    c=Counter(labels); n=sum(c.values()) or 1
    return {k:v/n for k,v in c.items()}
def drift_status(value, cfg):
    if value>=cfg.drift_psi_alert: return "alert"
    if value>=cfg.drift_psi_warn: return "warn"
    return "ok"
