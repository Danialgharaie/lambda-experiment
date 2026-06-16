import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sim import *
from budgeted_exp import run_policy, CHECKPOINTS, FINE_LAMBDAS, _ucb, STYLE, FIGURES

def scan(rho, seed=99):
    rng = np.random.default_rng(seed)
    data = {cp:{lam:[] for lam in FINE_LAMBDAS} for cp in CHECKPOINTS}
    for rep in range(40):
        q,scores,hits = generate(N,H,K,SIGMA,rho,rng)
        for lam in FINE_LAMBDAS:
            r = run_policy(q,scores,hits,_ucb(float(lam)),CHECKPOINTS)
            for cp,v in r.items(): data[cp][lam].append(np.array(v))
    return {cp:{lam:np.array(v) for lam,v in d.items()} for cp,d in data.items()}

def plot(data, rho, path):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        # LEFT: paired gain of best-fixed-lambda over lambda=0, with band
        ax = axes[0]
        meds, los, his = [], [], []
        for cp in CHECKPOINTS:
            arr0 = data[cp][0.0]
            mlam = {lam: np.median(data[cp][lam]) for lam in FINE_LAMBDAS}
            best = max(mlam, key=mlam.get)
            d = data[cp][best] - arr0
            meds.append(np.median(d)); los.append(np.percentile(d,16)); his.append(np.percentile(d,84))
        ax.fill_between(CHECKPOINTS, los, his, color="#d62728", alpha=0.15)
        ax.semilogx(CHECKPOINTS, meds, "o-", color="#d62728", lw=2, ms=6,
                    label="best fixed λ − (λ=0), paired")
        ax.axhline(0, color="gray", lw=1, linestyle=":")
        ax.axvline(N, color="gray", lw=0.6, linestyle=":")
        ax.set_xlabel("Extra measurements (log scale)")
        ax.set_ylabel("Recall@300 gain from exploring")
        ax.set_title(f"How much exploration buys — ρ={rho}")
        ax.legend(fontsize=8.5, loc="upper right")
        # RIGHT: recall vs lambda, plateau
        ax2 = axes[1]
        highlight = [CHECKPOINTS[1], CHECKPOINTS[3], CHECKPOINTS[5]]
        cmap = plt.cm.Blues(np.linspace(0.4, 0.9, len(highlight)))
        for cp, color in zip(highlight, cmap):
            m = [np.median(data[cp][lam]) for lam in FINE_LAMBDAS]
            lo = [np.percentile(data[cp][lam],16) for lam in FINE_LAMBDAS]
            hi = [np.percentile(data[cp][lam],84) for lam in FINE_LAMBDAS]
            ax2.plot(FINE_LAMBDAS, m, color=color, lw=1.5, label=f"budget={cp:,}")
            ax2.fill_between(FINE_LAMBDAS, lo, hi, color=color, alpha=0.15)
        ax2.axvline(0.5, color="gray", lw=1, linestyle=":", label="published λ=0.5")
        ax2.set_xlabel("λ"); ax2.set_ylabel("Recall@300")
        ax2.set_title(f"Recall is a plateau in λ — ρ={rho}")
        ax2.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(path); plt.close()
        print("saved", path.name)

d0 = scan(0.0)
plot(d0, 0.0, FIGURES / "budgeted_optimal_lambda_rho00.png")
