import numpy as np
from distances import euclidean_distance, cosine_distance
from sklearn.neighbors import NearestNeighbors


class KNNClassifier:
    def __init__(self, k, strategy, metric, weight, test_block_size=None):
        self.k = k
        self.strategy = strategy
        self.metric = metric
        self.weight = weight
        self.test_block_size = test_block_size
        self.model = None
        if self.strategy != "my_own":
            self.model = NearestNeighbors(n_neighbors=2, algorithm=strategy, metric=self.metric)
    def fit(self, X, y):
        self.X = X
        self.y = y
        self.targets = np.unique(y)
        self.t_count = self.targets.shape[0]
        if self.strategy != "my_own":
            self.model.fit(self.X)
    def private_find_kneighbors(self, X, return_distance=True):
        if self.metric == 'euclidean':
            dist = euclidean_distance(X, self.X)
        elif self.metric == 'cosine':
            dist = cosine_distance(X, self.X)
        sequence = np.argsort(dist, axis=1)
        return (np.take_along_axis(dist, sequence, axis=1)[:,:self.k], sequence[:, :self.k]) if return_distance else sequence[:, :self.k]
    def find_kneighbors(self, X, return_distance=True):
        if not self.test_block_size:
            return self.private_find_kneighbors(X, return_distance=return_distance)
        if return_distance:
            dist = []
        seq = []
        for i in range(0, X.shape[0], self.test_block_size):
            block = X[i:i + self.test_block_size]
            new_dist, new_seq = (self.private_find_kneighbors(block, return_distance=True)
                                if return_distance
                                else (None, self.private_find_kneighbors(block, return_distance=False)))
            if return_distance:
                dist.append(new_dist)
            seq.append(new_seq)
            
        return (np.vstack(dist), np.vstack(seq)) if return_distance else np.vstack(seq)

    def max_in_row(self, row):
        val, count = np.unique(row, return_counts=True)
        return val[np.argmax(count)]

    def weighted_max_in_raw(row):
        val, count = np.unique(row, return_counts=True)
        return val[np.argmax(count)]
    
    def predict(self, X):
        if self.strategy != "my_own":
            return self.model.predict(X)
        dist, seq = self.find_kneighbors(X)
        proc_targ = self.y[seq]
        if not self.weight:
            res = np.apply_along_axis(self.max_in_row, 1, proc_targ)
            return res
        else:
            w = 1 / (dist + 1e-5)
            votes = np.zeros((X.shape[0], self.t_count))
            rows = np.arange(X.shape[0])[:, np.newaxis]
            np.add.at(votes, (rows, proc_targ), w)
            return self.targets[votes.argmax(axis=1)]
        