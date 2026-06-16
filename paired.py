import numpy as np
from sim import *
from budgeted_exp import run_policy, CHECKPOINTS, FINE_LAMBDAS, _ucb

rng = np.random.default_rng(99)
# store per-rep recall for every (cp, lam)
data = {cp:{lam:[] for lam in FINE_LAMBDAS} for cp in CHECKPOINTS}
for rep in range(40):
    q,scores,hits = generate(N,H,K,SIGMA,0.0,rng)
    for lam in FINE_LAMBDAS:
        r = run_policy(q,scores,hits,_ucb(float(lam)),CHECKPOINTS)
        for cp,v in r.items(): data[cp][lam].append(v)

for cp in CHECKPOINTS:
    arr0 = np.array(data[cp][0.0])
    # find best fixed lambda by median
    meds = {lam: np.median(data[cp][lam]) for lam in FINE_LAMBDAS}
    best = max(meds, key=meds.get)
    arrb = np.array(data[cp][best])
    delta = arrb - arr0  # paired, same rep
    lo, md, hi = np.percentile(delta,16), np.median(delta), np.percentile(delta,84)
    frac_pos = (delta > 0).mean()
    print(f"budget={cp:>6} best_lam={best:.2f} | paired delta vs lam0: med={md:+.4f} [16-84: {lo:+.4f},{hi:+.4f}] frac_pos={frac_pos:.2f}")
