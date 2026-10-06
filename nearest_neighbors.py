import numpy as np
from distances import euclidean_distance, cosine_distance
from sklearn.neighbors import NearestNeighbors


class KNNClassifier:
    def __init__(self, k, strategy, metric, weights=False, test_block_size=None):
        self.k = k
        self.strategy = strategy
        self.metric = metric
        self.weights = weights
        self.test_block_size = test_block_size
        self.model = None
        if self.strategy != "my_own":
            self.model = NearestNeighbors(
                n_neighbors=self.k,
                algorithm=strategy,
                metric=self.metric)

    def fit(self, X, y):
        self.X = X
        self.y = y
        self.targets, self.y_i = np.unique(y, return_inverse=True)
        self.t_count = self.targets.shape[0]
        if self.strategy != "my_own":
            self.model.fit(self.X)

    def private_find_kneighbors(self, X, return_distance=True):
        if self.strategy != "my_own":
            return self.model.kneighbors(
                X, n_neighbors=self.k, return_distance=return_distance)
        if self.metric == 'euclidean':
            dist = euclidean_distance(X, self.X)
        elif self.metric == 'cosine':
            dist = cosine_distance(X, self.X)
        sequence = np.argpartition(dist, self.k - 1, axis=1)[:, :self.k]
        dist = np.take_along_axis(dist, sequence, axis=1)
        ind = np.argsort(dist, axis=1)
        dist = np.take_along_axis(dist, ind, axis=1)
        sequence = np.take_along_axis(sequence, ind, axis=1)
        return (dist,
                sequence) if return_distance else sequence

    def find_kneighbors(self, X, return_distance=True):
        if not self.test_block_size:
            return self.private_find_kneighbors(
                X, return_distance=return_distance)
        if return_distance:
            dist = []
        seq = []
        for i in range(0, X.shape[0], self.test_block_size):
            block = X[i:i + self.test_block_size]
            new_dist, new_seq = (
                self.private_find_kneighbors(
                    block, return_distance=True) if return_distance else (
                    None, self.private_find_kneighbors(
                        block, return_distance=False)))
            if return_distance:
                dist.append(new_dist)
            seq.append(new_seq)

        return (np.vstack(dist), np.vstack(seq)
                ) if return_distance else np.vstack(seq)

    def predict(self, X):
        res = self.find_kneighbors(
            X, return_distance=(
                True if self.weights else False))
        dist, seq = res if self.weights else (None, res)
        proc_targ = self.y_i[seq]
        if not self.weights:
            w = np.ones((X.shape[0], self.k))
        else:
            w = 1 / (dist + 1e-5)
        votes = np.zeros((X.shape[0], self.t_count))
        rows = np.arange(X.shape[0])[:, np.newaxis]
        np.add.at(votes, (rows, proc_targ), w)
        return self.targets[votes.argmax(axis=1)]
