import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")

def tokenize(text):
    return TOKEN_RE.findall(text.lower())

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = [tokenize(d) for d in corpus]
        self.k1=k1
        self.b=b
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(len(d) for d in corpus) / self.n_docs
        
        #Calculating document frequency
        self.doc_f = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.doc_f[term]+=1
        
    def idf(self, term):
        # classic IDF formula
        return math.log(
            1 + (self.n_docs - self.doc_f.get(term, 0) + 0.5) / (self.doc_f.get(term, 0) + 0.5)
        )
    
    def score(self, query, doc_index):
        q_tokens = tokenize(query)
        doc = self.corpus[doc_index]
        d_len = len(doc)
        f = Counter(doc)
        score = 0.0
        for term in q_tokens:
            f = f.get(term,0)
            if f==0:
                continue
            
            numerator = f * (self.k1 + 1) 
            denominator = f + self.k1 * (1 - self.b + self.b * (d_len / self.avg_dl))
            
            score += self.idf(term) * numerator/denominator
        return score
    
    
    def rank(self, query, top_k=10):
        scored = [(self.score(query, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:top_k]
        