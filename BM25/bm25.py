import math
from collections import Counter
from typing import List
import numpy as np


def idf(corpus: List[List[str]], term: str) -> float:
    raise NotImplementedError


def bm25_scores(corpus, query, k1=1.5, b=0.75):
    raise NotImplementedError


def rank(corpus, query, top_k, k1=1.5, b=0.75):
    raise NotImplementedError