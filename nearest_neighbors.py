import numpy as np
from distances import euclidean_distance, cosine_distance


class KNNClassifier:
    def __init__(self, k, strategy, metric, weight, test_block_size):
        self.k = k
        self.strategy = strategy
        self.metric = metric
        self.weight = weight
        self.test_block_size = test_block_size
    def fit(self, X, y):
        self.X = X
        self.y = y
        if self.metric == 'euclidean':
            self.dist = euclidean_distance(self.X, self.X)
        elif self.metric == 'cosine':
            self.dist = cosine_distance(self.X, self.X)
    def find_kneighbors(self, X, return_distance=True):
        if self.metric == 'euclidean':
            dist = euclidean_distance(X, X)
        elif self.metric == 'cosine':
            dist = cosine_distance(X, X)
        mask = ~np.eye(X.shape[0], dtype=bool)
        dist = dist[mask].reshape(X.shape[0], -1)[:, :self.k]
        sequence = np.argsort(dist, axis=1)
        return (dist[sequence], sequence) if return_distance else dist[sequence]
        