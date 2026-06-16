"""
Version A: Static lambda sweep.

All K engines score all N compounds. Rank by mean + lambda * std.
Shows that lambda matters less than you'd expect when measurement is free —
the cascade's irreversibility is doing most of the damage, not the choice of lambda.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

from sim import generate, recall_at, rank_static, rank_cascade, N, H, K, SIGMA, CASCADE_FRACS, NREPS, L

LAMBDAS = [-0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 5.0]
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]
L_RANGE = np.arange(10, 601, 10)

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)

STYLE = {
    "font.family": "monospace",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
}


def run_recall_curves(rho, lams, nreps=NREPS, seed=42):
    rng = np.random.default_rng(seed)
    static = {lam: np.zeros((nreps, len(L_RANGE))) for lam in lams}
    cascade = np.zeros((nreps, len(L_RANGE)))

    for rep in range(nreps):
        q, scores, hits = generate(N, H, K, SIGMA, rho, rng)
        surv = rank_cascade(scores[:, :len(CASCADE_FRACS)], CASCADE_FRACS)
        n_surv = len(surv)
        for j, Lj in enumerate(L_RANGE):
            cascade[rep, j] = recall_at(surv, hits, min(Lj, n_surv))
            for lam in lams:
                static[lam][rep, j] = recall_at(rank_static(scores, lam), hits, Lj)

    return static, cascade


def run_lambda_rho_sweep(lams, rhos, nreps=NREPS, seed=42):
    results = {}
    for rho in rhos:
        rng = np.random.default_rng(seed + int(rho * 1000))
        r = {lam: np.zeros(nreps) for lam in lams}
        for rep in range(nreps):
            q, scores, hits = generate(N, H, K, SIGMA, rho, rng)
            for lam in lams:
                r[lam][rep] = recall_at(rank_static(scores, lam), hits, L)
        results[rho] = r
    return results


def plot_recall_curves(static, cascade, rho, path):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(static)))

        for (lam, data), color in zip(static.items(), colors):
            med = np.median(data, axis=0)
            lo = np.percentile(data, 16, axis=0)
            hi = np.percentile(data, 84, axis=0)
            ax.plot(L_RANGE, med, color=color, label=f"λ={lam:+.2f}", lw=1.5)
            ax.fill_between(L_RANGE, lo, hi, color=color, alpha=0.12)

        cas_med = np.median(cascade, axis=0)
        cas_lo = np.percentile(cascade, 16, axis=0)
        cas_hi = np.percentile(cascade, 84, axis=0)
        ax.plot(L_RANGE, cas_med, "k--", label="cascade (3 engines)", lw=1.8)
        ax.fill_between(L_RANGE, cas_lo, cas_hi, color="black", alpha=0.08)

        ax.axvline(L, color="gray", lw=0.8, linestyle=":")
        ax.set_xlabel("Shortlist size L")
        ax.set_ylabel("Recall@L")
        ax.set_title(f"Static λ sweep — ρ={rho}  (all 4 engines on all {N:,} compounds)")
        ax.legend(fontsize=8, ncol=2, loc="lower right")
        ax.set_ylim(0, 1.02)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  saved {path.name}")


def plot_lambda_vs_rho(results, lams, rhos, path):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(rhos)))

        for rho, color in zip(rhos, colors):
            meds = [np.median(results[rho][lam]) for lam in lams]
            lo = [np.percentile(results[rho][lam], 16) for lam in lams]
            hi = [np.percentile(results[rho][lam], 84) for lam in lams]
            ax.plot(lams, meds, color=color, label=f"ρ={rho}", lw=1.5, marker="o", ms=4)
            ax.fill_between(lams, lo, hi, color=color, alpha=0.12)

        ax.axvline(0.5, color="gray", lw=1, linestyle=":", label="published λ=0.5")
        ax.set_xlabel("λ")
        ax.set_ylabel(f"Recall@{L}")
        ax.set_title(f"Static: Recall@{L} vs λ across error correlations")
        ax.legend(fontsize=8, loc="lower left")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  saved {path.name}")


def main():
    print("Version A: Static λ sweep")

    print("  Recall curves at ρ=0 ...")
    s0, c0 = run_recall_curves(rho=0.0, lams=LAMBDAS)
    plot_recall_curves(s0, c0, rho=0.0, path=FIGURES / "static_recall_curves_rho0.png")

    print("  Recall curves at ρ=1 ...")
    s1, c1 = run_recall_curves(rho=1.0, lams=LAMBDAS)
    plot_recall_curves(s1, c1, rho=1.0, path=FIGURES / "static_recall_curves_rho1.png")

    print("  λ vs ρ sweep ...")
    lr = run_lambda_rho_sweep(LAMBDAS, RHOS)
    plot_lambda_vs_rho(lr, LAMBDAS, RHOS, path=FIGURES / "static_lambda_vs_rho.png")

    # Print a summary table
    print(f"\n  Recall@{L} summary (median over {NREPS} reps):")
    print(f"  {'rho':>6}  {'lam':>8}  {'recall':>8}")
    for rho in [0.0, 0.5, 1.0]:
        for lam in [0.0, 0.5, 2.0]:
            med = np.median(lr[rho][lam])
            print(f"  {rho:>6.2f}  {lam:>8.2f}  {med:>8.4f}")


if __name__ == "__main__":
    main()
