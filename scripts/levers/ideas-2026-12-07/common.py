"""Shared helpers for this folder's scripts: the row cache, head-to-head rows, scores, a small logistic fit."""
import math, os, pickle
import numpy as np

CACHE = os.environ.get('IDEAS_CACHE', '/tmp/claude-1000/s/187541336891/scratchpad/ideas')
RACES = ('human', 'orc', 'undead', 'nightelf')
# bursts whose current and evals are 291's EMA with the hero rule, its forks' EMAs or its play-time variants: the
# "near-equal policies under the current recipe" pool
PEER = ('299', '296s', 'temp', '294s', '300', '301', '302', 'aa', 'r1s', '299b', '303', 'mined')
ELO = 400 / math.log(10)  # 173.7: Elo per unit of log-odds


def rows():
    return pickle.load(open(CACHE + '/rows.pkl', 'rb'))


def traces():
    return pickle.load(open(CACHE + '/traces.pkl', 'rb'))


def sc(o):
    return 1.0 if o > 0 else (0.0 if o < 0 else 0.5)


def h2h(rs, bursts=PEER):
    """The head-to-head rows (the current's side is the row's; the eval is the opponent)."""
    return [r for r in rs if r.get('eval_key', '').startswith('vs ') and (bursts is None or r['burst'] in bursts)
            and r.get('prod') and r.get('opp_prod')]


def vs_ai(rs, bursts=PEER, handicap=None):
    return [r for r in rs if r.get('opponent', '').startswith('script:ai-insane') and r.get('handicap') == handicap
            and (bursts is None or r['burst'] in bursts)]


def mean_se(xs):
    xs = np.asarray(xs, float)
    n = len(xs)
    if n == 0:
        return float('nan'), float('nan'), 0
    return xs.mean(), (xs.std(ddof=1) / math.sqrt(n) if n > 1 else float('nan')), n


def logit(X, y, w=None, l2=1e-6, iters=60):
    """Logistic regression by Newton steps (y in [0, 1]: a tie is 0.5). Returns the coefficients, their SEs."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    b = np.zeros(k)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (w * (y - p)) - l2 * b
        H = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(k)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    H = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(k)
    # sandwich SE (robust: ties and misspecification)
    S = (X * (w * (y - p))[:, None])
    cov = np.linalg.inv(H) @ (S.T @ S) @ np.linalg.inv(H)
    return b, np.sqrt(np.diag(cov))


def auc(score, y):
    """Area under the ROC curve (y 0/1), ties in score counted half."""
    score = np.asarray(score, float)
    y = np.asarray(y)
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(np.concatenate([pos, neg]), kind='mergesort')
    s = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
