def split(rows, fraction, seed=42):
    import random
    idx=list(range(len(rows))); random.Random(seed).shuffle(idx)
    k=int(len(rows)*fraction); test=set(idx[:k])
    return [r for i,r in enumerate(rows) if i not in test],[r for i,r in enumerate(rows) if i in test]
def metrics(y_true, y_pred, labels):
    per={}
    for l in labels:
        tp=sum(1 for a,b in zip(y_true,y_pred) if a==l and b==l); fp=sum(1 for a,b in zip(y_true,y_pred) if a!=l and b==l); fn=sum(1 for a,b in zip(y_true,y_pred) if a==l and b!=l)
        prec=tp/(tp+fp) if tp+fp else 0.0; rec=tp/(tp+fn) if tp+fn else 0.0; f1=2*prec*rec/(prec+rec) if prec+rec else 0.0
        per[l]={"precision":round(prec,4),"recall":round(rec,4),"f1":round(f1,4),"support":tp+fn}
    acc=sum(1 for a,b in zip(y_true,y_pred) if a==b)/len(y_true) if y_true else 0.0
    macro_f1=sum(v["f1"] for v in per.values())/len(per) if per else 0.0
    return {"accuracy":round(acc,4),"macro_f1":round(macro_f1,4),"per_label":per}
