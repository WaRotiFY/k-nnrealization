import numpy as np
from nearest_neighbors import KNNClassifier

if not hasattr(np, 'int'):
    np.int = int


def accuracy(pred, target):
    return np.sum(pred == target) / target.shape[0]


def kfold(n, n_folds):
    if n <= 0:
        return []
    elif n_folds > n:
        raise ValueError("Too many folds")
    elif n == 1:
        return [(np.arange(n), [])]
    data = []
    res = np.arange(n)
    koeff_f = n % n_folds
    koeff = n // n_folds
    mask_true = np.ones(n - koeff - (1 if koeff_f else 0), dtype=bool)
    mask_true = np.concatenate(
        [np.zeros(koeff + (1 if koeff_f else 0), dtype=bool), mask_true])
    mask_false = ~mask_true
    roll_koeff = koeff + (1 if koeff_f else 0)
    flag = koeff_f
    for i in range(n_folds):
        if not koeff_f and flag:
            mask_false[((koeff + 1) * (i + 1) - 1) % n] = False
            mask_true[((koeff + 1) * (i + 1) - 1) % n] = True
            roll_koeff = koeff
        data.append((res[mask_true], res[mask_false]))
        mask_true = np.roll(mask_true, roll_koeff)
        mask_false = np.roll(mask_false, roll_koeff)
        koeff_f -= 1
    return data


def knn_cross_val_score(X, y, k_list, score, cv=None, **kwargs):
    k_max = max(k_list)
    if cv is None:
        cv = kfold(X.shape[0], n_folds=3)
    res = {k: np.zeros(len(cv)) for k in k_list}
    weights = kwargs.get('weights', False)
    for i, (train, valid) in enumerate(cv):
        model = KNNClassifier(k_max, **kwargs)
        model.fit(X[train], y[train])
        k_max_dist, k_max_seq = model.find_kneighbors(
            X[valid], return_distance=True)
        targets, y_i = np.unique(y[train], return_inverse=True)
        for k in k_list:
            pred = private_predict(
                targets,
                y_i,
                X[valid].shape[0],
                k,
                k_max_dist,
                k_max_seq,
                weights)
            if score == 'accuracy':
                res[k][i] = accuracy(pred, y[valid])
    return res


def private_predict(targets, y_i, data_count, k, distance, sequence, weights):
    t_count = targets.shape[0]
    proc_targ = y_i[sequence][:, :k]
    if not weights:
        w = np.ones((data_count, k))
    else:
        w = 1 / (distance[:, :k] + 1e-5)
    votes = np.zeros((data_count, t_count))
    rows = np.arange(data_count)[:, np.newaxis]
    np.add.at(votes, (rows, proc_targ), w)
    return targets[votes.argmax(axis=1)]
