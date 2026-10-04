import numpy as np


def kfold(n, n_folds):
    if n <= 0:
        return []
    elif n_folds > n:
        raise KeyError("Too many folds")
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
    if cv == None:
        cv = kfold(len(X), n_folds)
    for train, valid in cv:
        model = KNNClassifier(k_max, **kwargs)
        model.fit(X[train], y[train])
        model.find_kneighbors(X, )
