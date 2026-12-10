import numpy as np

def normalize_rows(X):
    '''Normalize rows whether 1D (query vector in this case) or whether 2D (document vectors)'''
    if X.ndim==1:
        #query vector in this problem statement 
        norm = np.linalg.norm(X)
        return X if norm==0 else X / norm
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    safe = np.where(norm>0, norm, 1.0)
    return X/safe

def cosine_similarity(Q, D):
    return normalize_rows(Q)@normalize_rows(D).T

def solve(query, docs, k):
    query = np.asarray(query, dtype=float)
    docs = np.asarray(docs, dtype=float)
    k = int(k)
    
    #fail first on invaid ims
    if query.ndim!=1 or query.size==0:
        raise ValueError('Query must be a non-empty 1-D vector')
    if docs.size==0:
        #empty database
        return {'top_k': np.asarray([], dtype=float)}
    if docs.ndim!=2 or docs.shape[1] != query.shape[0]:
        raise ValueError('Query and Document dimension mismatch')
    
    if k<=0:
        return {'top_k': np.asarray([], dtype=float)}
    
    
    scores = cosine_similarity(query, docs)
    order = np.argsort(-scores, kind='stable')
    return {'top_k': [int(i) for i in order[:k]]}
    
if __name__=='__main__':
    print('Enter query vector')
    query = list(map(float, input().split()))
    print(f'Query shape is: {len(query)}')
    
    print('Enter dimensions of document vector. Note:- column dimension must match query dimension')
    n, m = map(int, input().split())

    docs = []
    for _ in range(n):
        row = list(map(float, input().split()))
        docs.append(row)
    
    print('Enter k size: ')
    k = int(input())
    
    print(solve(query, docs, k))
