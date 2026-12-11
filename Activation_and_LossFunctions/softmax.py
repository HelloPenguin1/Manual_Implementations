import math 
import numpy as np
from typing import Sequence

def softmax(logits: Sequence[float]):
    '''Computes the numerical stable softmax probabilities for a 1D sequence  Without NUMPY
    
    '''
    if not logits:
        raise ValueError('Input sequence cannot be empty')
    
    max_logits = max(logits)
    exps = [math.exp(x - max_logits) for x in logits]
    sum_exps = sum(exps)
    return [val/sum_exps for val in exps]

def softmax1d_with_numpy(logits):
    '''
    Computes softmax using numpy library for 1D nummpy array sequence
    '''
    
    logits = np.asarray(logits, dtype=float)
    logits_shifted = logits - np.max(logits)
    probabilities = np.exp(logits_shifted) / np.sum(np.exp(logits_shifted))
    return probabilities


def softmax2d_with_numpy(logits):
    '''
    Computes softmax for multidimensional arrays
    '''
    
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(logits_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    


