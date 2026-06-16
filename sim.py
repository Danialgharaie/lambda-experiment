"""Core simulation primitives shared by both experiments."""
import numpy as np

N = 6000
H = 120
K = 4
SIGMA = 1.0
CASCADE_FRACS = (0.35, 0.30, 0.30)  # 3-stage cascade uses engines 0-2
NREPS = 40
L = 300


def generate(N, H, K, sigma, rho, rng):
    q = rng.standard_normal(N)
    hits = frozenset(np.argsort(q)[-H:])
    z = rng.standard_normal(N)
    eta = rng.standard_normal((N, K))
    e = np.sqrt(rho) * z[:, None] + np.sqrt(1 - rho) * eta
    return q, q[:, None] + sigma * e, hits


def recall_at(ranked, hits, L):
    return len(set(int(i) for i in ranked[:L]) & set(hits)) / len(hits)


def rank_static(scores, lam):
    agg = scores.mean(axis=1) + lam * scores.std(axis=1)
    return np.argsort(agg)[::-1]


def rank_cascade(scores, fracs):
    """Returns ranked array of survivors only (recall plateaus beyond len(survivors))."""
    surv = np.arange(len(scores))
    for k, f in enumerate(fracs):
        n = max(1, int(f * len(surv)))
        order = np.argsort(scores[surv, k])[::-1]
        surv = surv[order[:n]]
    last = np.argsort(scores[surv, len(fracs) - 1])[::-1]
    return surv[last]
