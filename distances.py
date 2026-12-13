import numpy as np


def euclidean_distance(X, Y):
    X_proc = np.sum(X ** 2, axis=1)
    Y_proc = np.sum(Y ** 2, axis=1)
    return np.sqrt(np.maximum(
        X_proc[:, np.newaxis] + Y_proc[np.newaxis, :] - 2 * X @ Y.T, 0))


def cosine_distance(X, Y):
    X_proc = np.sum(X ** 2, axis=1)
    Y_proc = np.sum(Y ** 2, axis=1)
    return np.array(1) - X @ Y.T / (np.sqrt(X_proc[:, np.newaxis])
                                    @ np.sqrt(Y_proc[np.newaxis, :]))
