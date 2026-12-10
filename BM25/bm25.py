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
        self.avg_dl = sum(len(d) for d in self.corpus) / self.n_docs
        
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
        freq = Counter(doc)
        score = 0.0
        for term in set(q_tokens):
            f = freq.get(term,0)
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
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
    
if __name__ == "__main__":
    corpus = [
        "machine learning improves healthcare",
        "deep learning is a subset of machine learning",
        "artificial intelligence uses machine learning",
        "healthcare systems use artificial intelligence",
        "deep learning improves image recognition",
        "machine learning and deep learning",
        "natural language processing uses artificial intelligence",
        "image recognition uses neural networks",
        "neural networks power deep learning",
        "healthcare data requires privacy protection"
    ]

    bm25 = BM25(corpus)

    # 1. Tokenization
    print("\n--- TOKENIZATION ---")
    print(tokenize("Machine Learning, AI 2026!"))

    # 2. Document Frequency
    print("\n--- DOCUMENT FREQUENCY ---")
    print(bm25.doc_f)

    # 3. IDF
    print("\n--- IDF ---")
    print("Learning:", bm25.idf("learning"))
    print("Privacy:", bm25.idf("privacy"))
    print("Python:", bm25.idf("python"))

    # 4. Average Document Length
    print("\n--- AVERAGE DOCUMENT LENGTH ---")
    print("Average document length:", bm25.avg_dl)

    # 5. BM25 scoring for individual documents
    print("\n--- INDIVIDUAL DOCUMENT SCORES ---")
    query = "machine learning healthcare"

    for i in range(bm25.n_docs):
        score = bm25.score(query, i)
        print(f"Document {i}: {score:.4f} | {corpus[i]}")

    # 6. Ranking
    print("\n--- TOP 3 RANKED DOCUMENTS ---")
    results = bm25.rank(query, top_k=3)

    for rank, (score, idx) in enumerate(results, start=1):
        print(f"Rank {rank}: Score={score:.4f} | Document={corpus[idx]}")

    # 7. No matching query terms
    print("\n--- NO MATCHING TERMS ---")
    results = bm25.rank("quantum computing blockchain", top_k=3)
    print(results)

    # 8. Repeated query terms
    print("\n--- REPEATED QUERY TERMS ---")
    print("Original:", bm25.score("machine learning", 0))
    print("Repeated:", bm25.score("machine machine learning", 0))

    # 9. Top K greater than corpus size
    print("\n--- TOP K GREATER THAN CORPUS SIZE ---")
    print(bm25.rank("machine learning", top_k=20))

    # 10. Empty query
    print("\n--- EMPTY QUERY ---")
    print(bm25.rank("", top_k=3))