import numpy as np
from sim import *
from budgeted_exp import get_policies, run_policy, CHECKPOINTS, FINE_LAMBDAS, _ucb

def scan(rho, seed=99):
    rng = np.random.default_rng(seed)
    out = {cp:{lam:[] for lam in FINE_LAMBDAS} for cp in CHECKPOINTS}
    for rep in range(40):
        q,scores,hits = generate(N,H,K,SIGMA,rho,rng)
        for lam in FINE_LAMBDAS:
            r = run_policy(q,scores,hits,_ucb(float(lam)),CHECKPOINTS)
            for cp,v in r.items(): out[cp][lam].append(v)
    return out

lam05 = min(FINE_LAMBDAS, key=lambda x: abs(x-0.5))
for rho in [0.0, 1.0]:
    out = scan(rho)
    print(f"=== rho={rho} (lambda nearest 0.5 = {lam05:.2f}) ===")
    for cp in CHECKPOINTS:
        meds = {lam: np.median(out[cp][lam]) for lam in FINE_LAMBDAS}
        best = max(meds, key=meds.get)
        print(f"  budget={cp:>6}: opt_lam={best:.2f} r={meds[best]:.3f} | lam0={meds[0.0]:.3f} lam0.5={meds[lam05]:.3f}")
