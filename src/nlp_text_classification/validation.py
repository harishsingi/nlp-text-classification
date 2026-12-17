def validate(rows, cfg):
    good=[]; bad=[]; seen=set()
    for r in rows:
        reasons=[]
        pid=r.get("post_id")
        if not pid: reasons.append("missing_post_id")
        elif pid in seen: reasons.append("duplicate_post_id")
        else: seen.add(pid)
        text=(r.get("text") or "").strip()
        if not text: reasons.append("empty_text")
        elif len(text.split())<3: reasons.append("text_too_short")
        if r.get("topic") is not None and r.get("topic") not in cfg.topics: reasons.append("unknown_topic")
        if r.get("sentiment") is not None and r.get("sentiment") not in cfg.sentiments: reasons.append("unknown_sentiment")
        if reasons: bad.append({"row":r,"reasons":reasons})
        else: good.append(r)
    return good,bad
