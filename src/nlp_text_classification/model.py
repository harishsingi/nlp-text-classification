import math
from collections import Counter, defaultdict
from .tokenize import TfidfVectorizer, tokens, ngrams
class NaiveBayesClassifier:
    """Multinomial-style NB over TF-IDF features, with per-token explanations."""
    def __init__(self):
        self.vec=TfidfVectorizer(); self.labels=[]; self.log_prior={}; self.log_prob={}
    def fit(self, texts, labels):
        self.vec.fit(texts); self.labels=sorted(set(labels))
        counts={l: Counter() for l in self.labels}; totals=Counter(labels)
        docs={l:0 for l in self.labels}
        for text,label in zip(texts,labels):
            feats=self.vec.transform_one(text)
            for t,v in feats.items(): counts[label][t]+=v
            docs[label]+=1
        n=sum(totals.values()); vocab=len(self.vec.vocab) or 1
        for l in self.labels:
            self.log_prior[l]=math.log(docs[l]/n)
            denom=sum(counts[l].values())+vocab*0.1
            self.log_prob[l]={t: math.log((counts[l].get(t,0)+0.1)/denom) for t in self.vec.vocab}
        return self
    def predict_one(self, text):
        feats=self.vec.transform_one(text)
        scores={}
        for l in self.labels:
            s=self.log_prior[l]
            for t,v in feats.items():
                if t in self.log_prob[l]: s+=v*self.log_prob[l][t]
            scores[l]=s
        best=max(scores, key=scores.get)
        # softmax for a calibrated-ish confidence
        m=max(scores.values()); exps={k: math.exp(v-m) for k,v in scores.items()}; tot=sum(exps.values())
        probs={k: v/tot for k,v in exps.items()}
        # explanation: tokens pushing toward best vs runner-up
        others=[l for l in self.labels if l!=best]
        contrib=[]
        for t,v in feats.items():
            if t in self.log_prob[best]:
                rival=max(self.log_prob[o].get(t,-10) for o in others) if others else -10
                contrib.append((t, v*(self.log_prob[best][t]-rival)))
        contrib.sort(key=lambda x:-x[1])
        return {"label":best,"confidence":round(probs[best],4),"probabilities":{k:round(v,4) for k,v in sorted(probs.items())},"top_tokens":[t for t,_ in contrib[:3]]}
