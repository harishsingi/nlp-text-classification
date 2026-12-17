import re, math
STOP = set("the a an and or to of in is it my i was this that for on with as at by from be are were has have had not no".split())
def tokens(text):
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    return [w for w in words if w not in STOP and len(w) > 1]
def ngrams(toks, n_max=2):
    out = list(toks)
    for n in range(2, n_max+1):
        out += [" ".join(toks[i:i+n]) for i in range(len(toks)-n+1)]
    return out
class TfidfVectorizer:
    def __init__(self, n_max=2): self.n_max=n_max; self.idf={}; self.vocab=[]
    def fit(self, docs):
        from collections import Counter
        df=Counter()
        for d in docs:
            for t in set(ngrams(tokens(d), self.n_max)): df[t]+=1
        n=max(len(docs),1)
        self.vocab=sorted(df)
        self.idf={t: math.log((1+n)/(1+df[t]))+1.0 for t in self.vocab}
        return self
    def transform_one(self, doc):
        from collections import Counter
        c=Counter(ngrams(tokens(doc), self.n_max))
        vec={t: c[t]*self.idf[t] for t in c if t in self.idf}
        norm=math.sqrt(sum(v*v for v in vec.values())) or 1.0
        return {t: v/norm for t,v in vec.items()}
