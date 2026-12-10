
import numpy as np

def naive_cos_similarity(a, b):
    '''
    Cosine Similarity -> measures how similar the direction of two vectors is
     - by calculating the cosine of the angle between them
     
    Why divide by product of magnitude? -> normalizes the dot product such that the result represents 
    directional similarity rather than vector size
    
    ASSUMPTIONS of this particular version...
    1. Both vectors are one-dimensional
    2. Both vectors have equal length (hence, np.dot is able to be used)
    3. A zero vector returns a similarity of 0 by convention (cosine similarity is otherwise undefined)
    '''
    
    #convert to numpy arr for operations
    a,b = np.asarray(a), np.asarray(b)
    
    dot_p = np.dot(a,b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_p / (norm_a * norm_b)




if __name__=="__main__":
    # a = [1, 2, 3]   #only works with 1-D vectors of the same size
    # b = [4, 5, 6]

    a = list(map(int,(input().split())))
    b = list(map(int,(input().split())))
    
    print(a)
    
    print(naive_cos_similarity(a, b))