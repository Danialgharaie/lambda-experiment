"""
Version B: Budgeted lambda experiment.

Initial screen: 1 engine scores all N compounds (cheap pass).
Extra budget B: B more (compound, engine) evaluations, allocated by policy.
Policy controls the exploration-exploitation tradeoff.

This is where lambda becomes load-bearing: when you can't measure everything,
the choice of how aggressively to chase uncertain compounds matters.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sim import generate, recall_at, N, H, K, SIGMA, NREPS, L

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)

INITIAL_K = 1
# Checkpoints as extra measurement counts beyond the initial screen
CHECKPOINTS = [300, 600, 1_200, 2_400, 6_000, 12_000, 18_000]
RHOS = [0.0, 0.5, 1.0]

STYLE = {
    "font.family": "monospace",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
}

# ── policies ──────────────────────────────────────────────────────────────────
# Each policy receives (sum_s, n_meas, eligible, step, q) and returns an index.
# sum_s[i]  = cumulative score sum for compound i
# n_meas[i] = number of engines that have scored compound i
# eligible  = indices of compounds with remaining unmeasured engines
# step      = total extra measurements made so far
# q         = true hidden quality (only oracle uses this)
#
# Posterior (N(0,1) prior, N(q,sigma=1) likelihood):
#   post_mean[i] = sum_s[i] / (n_meas[i] + 1)
#   post_std[i]  = 1 / sqrt(n_meas[i] + 1)

def _pm_ps(sum_s, n_meas, eligible):
    n = n_meas[eligible].astype(float)
    pm = sum_s[eligible] / (n + 1.0)
    ps = 1.0 / np.sqrt(n + 1.0)
    return pm, ps


def exploit(sum_s, n_meas, eligible, step, q):
    pm, _ = _pm_ps(sum_s, n_meas, eligible)
    return eligible[np.argmax(pm)]


def explore(sum_s, n_meas, eligible, step, q):
    _, ps = _pm_ps(sum_s, n_meas, eligible)
    return eligible[np.argmax(ps)]


def _ucb(lam):
    def policy(sum_s, n_meas, eligible, step, q):
        pm, ps = _pm_ps(sum_s, n_meas, eligible)
        return eligible[np.argmax(pm + lam * ps)]
    policy.__name__ = f"ucb_{lam}"
    return policy


def ucb_adaptive(sum_s, n_meas, eligible, step, q):
    pm, ps = _pm_ps(sum_s, n_meas, eligible)
    lam = np.sqrt(2.0 * np.log(step + 2))
    return eligible[np.argmax(pm + lam * ps)]


def _make_thompson(rng):
    def policy(sum_s, n_meas, eligible, step, q):
        pm, ps = _pm_ps(sum_s, n_meas, eligible)
        samples = pm + ps * rng.standard_normal(len(eligible))
        return eligible[np.argmax(samples)]
    return policy


def oracle(sum_s, n_meas, eligible, step, q):
    return eligible[np.argmax(q[eligible])]


def get_policies(rng):
    return {
        "exploit (λ=0)":    exploit,
        "explore":          explore,
        "λ=0.25":           _ucb(0.25),
        "λ=0.5 (post 3)":  _ucb(0.5),
        "λ=1":              _ucb(1.0),
        "λ=2":              _ucb(2.0),
        "ucb adaptive":     ucb_adaptive,
        "thompson":         _make_thompson(rng),
        "oracle":           oracle,
    }

# ── simulation ────────────────────────────────────────────────────────────────

def run_policy(q, scores, hits, policy_fn, checkpoints, initial_k=INITIAL_K, shortlist=L):
    """Run one policy replicate; return {checkpoint: recall}."""
    N_c, K_c = scores.shape
    sum_s = np.zeros(N_c)
    n_meas = np.zeros(N_c, dtype=int)

    for k in range(initial_k):
        sum_s += scores[:, k]
    n_meas[:] = initial_k

    recalls = {}
    step = 0

    for cp in sorted(checkpoints):
        while step < cp:
            eligible = np.where(n_meas < K_c)[0]
            if len(eligible) == 0:
                break
            chosen = int(policy_fn(sum_s, n_meas, eligible, step, q))
            k_next = int(n_meas[chosen])
            sum_s[chosen] += scores[chosen, k_next]
            n_meas[chosen] += 1
            step += 1

        pm = sum_s / (n_meas + 1.0)
        recalls[cp] = recall_at(np.argsort(pm)[::-1], hits, shortlist)

    return recalls


def run_experiment(rho, policies, checkpoints, nreps=NREPS, seed=42):
    """Returns {policy_name: {checkpoint: np.array of recalls}}."""
    rng = np.random.default_rng(seed)
    out = {name: {cp: [] for cp in checkpoints} for name in policies}

    for rep in range(nreps):
        if (rep + 1) % 10 == 0:
            print(f"    rep {rep+1}/{nreps}")
        q, scores, hits = generate(N, H, K, SIGMA, rho, rng)
        for name, fn in policies.items():
            r = run_policy(q, scores, hits, fn, checkpoints)
            for cp, val in r.items():
                out[name][cp].append(val)

    return {name: {cp: np.array(v) for cp, v in cps.items()} for name, cps in out.items()}

# ── find optimal fixed-lambda ─────────────────────────────────────────────────

FINE_LAMBDAS = np.linspace(0, 3, 31)


def run_lambda_scan(rho, checkpoints, nreps=NREPS, seed=99):
    """Sweep fine-grained lambda values; return {checkpoint: {lam: recall_array}}."""
    rng = np.random.default_rng(seed)
    out = {cp: {lam: [] for lam in FINE_LAMBDAS} for cp in checkpoints}

    for rep in range(nreps):
        if (rep + 1) % 10 == 0:
            print(f"    rep {rep+1}/{nreps}")
        q, scores, hits = generate(N, H, K, SIGMA, rho, rng)
        for lam in FINE_LAMBDAS:
            fn = _ucb(float(lam))
            r = run_policy(q, scores, hits, fn, checkpoints)
            for cp, val in r.items():
                out[cp][lam].append(val)

    return {cp: {lam: np.array(v) for lam, v in lams.items()} for cp, lams in out.items()}

# ── plots ─────────────────────────────────────────────────────────────────────

POLICY_COLORS = {
    "exploit (λ=0)":    "#1f77b4",
    "explore":          "#ff7f0e",
    "λ=0.25":           "#9ecae1",
    "λ=0.5 (post 3)":  "#2ca02c",
    "λ=1":              "#d62728",
    "λ=2":              "#9467bd",
    "ucb adaptive":     "#8c564b",
    "thompson":         "#e377c2",
    "oracle":           "#7f7f7f",
}


def plot_recall_vs_budget(results, policies, checkpoints, rho, path):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))

        for name in policies:
            if name not in results:
                continue
            data = results[name]
            xs = checkpoints
            meds = [np.median(data[cp]) for cp in xs]
            lo = [np.percentile(data[cp], 16) for cp in xs]
            hi = [np.percentile(data[cp], 84) for cp in xs]
            ls = "--" if name == "oracle" else "-"
            lw = 1.2 if name not in ("oracle",) else 1.8
            ax.semilogx(xs, meds, color=POLICY_COLORS.get(name, "black"),
                        label=name, lw=lw, linestyle=ls)
            ax.fill_between(xs, lo, hi, color=POLICY_COLORS.get(name, "black"), alpha=0.08)

        ax.axvline(N, color="gray", lw=0.8, linestyle=":", label=f"budget=N={N:,}")
        ax.set_xlabel("Extra measurements (log scale)")
        ax.set_ylabel(f"Recall@{L}")
        ax.set_title(f"Budgeted policies — ρ={rho}  (initial: 1 engine × {N:,} compounds)")
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
        ax.set_ylim(0, 1.02)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  saved {path.name}")


def plot_optimal_lambda(scan_results, checkpoints, rho, path):
    """Show optimal fixed-λ and the recall envelope across λ values."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        # Left: optimal lambda vs budget
        ax = axes[0]
        opt_lams = []
        for cp in checkpoints:
            meds = {lam: np.median(scan_results[cp][lam]) for lam in FINE_LAMBDAS}
            opt_lam = max(meds, key=meds.get)
            opt_lams.append(opt_lam)
        ax.semilogx(checkpoints, opt_lams, "o-", color="#d62728", lw=2, ms=6)
        ax.axhline(0.5, color="gray", lw=1, linestyle=":", label="published λ=0.5")
        ax.set_xlabel("Extra measurements (log scale)")
        ax.set_ylabel("Optimal λ (maximises median Recall@300)")
        ax.set_title(f"Optimal λ vs budget — ρ={rho}")
        ax.legend(fontsize=9)
        ax.axvline(N, color="gray", lw=0.6, linestyle=":")

        # Right: recall vs lambda at three budget levels
        ax2 = axes[1]
        highlight = [checkpoints[1], checkpoints[3], checkpoints[5]]
        cmap = plt.cm.Blues(np.linspace(0.4, 0.9, len(highlight)))
        for cp, color in zip(highlight, cmap):
            meds = [np.median(scan_results[cp][lam]) for lam in FINE_LAMBDAS]
            lo = [np.percentile(scan_results[cp][lam], 16) for lam in FINE_LAMBDAS]
            hi = [np.percentile(scan_results[cp][lam], 84) for lam in FINE_LAMBDAS]
            ax2.plot(FINE_LAMBDAS, meds, color=color, lw=1.5, label=f"budget={cp:,}")
            ax2.fill_between(FINE_LAMBDAS, lo, hi, color=color, alpha=0.15)
        ax2.axvline(0.5, color="gray", lw=1, linestyle=":", label="published λ=0.5")
        ax2.set_xlabel("λ")
        ax2.set_ylabel(f"Recall@{L}")
        ax2.set_title(f"Recall vs λ at selected budgets — ρ={rho}")
        ax2.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  saved {path.name}")


def plot_rho_comparison(results_by_rho, policies, rho_values, checkpoint, path):
    """Bar chart: recall for each policy at a fixed budget, across rho values."""
    with plt.rc_context(STYLE):
        n_pol = len(policies)
        n_rho = len(rho_values)
        x = np.arange(n_pol)
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 5))
        rho_colors = plt.cm.Oranges(np.linspace(0.4, 0.85, n_rho))

        for ri, (rho, color) in enumerate(zip(rho_values, rho_colors)):
            meds = [np.median(results_by_rho[rho][name][checkpoint]) for name in policies]
            ax.bar(x + ri * width, meds, width, label=f"ρ={rho}", color=color, edgecolor="white")

        ax.set_xticks(x + width)
        ax.set_xticklabels(policies, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel(f"Recall@{L}")
        ax.set_title(f"Policy × error correlation — budget={checkpoint:,}")
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.02)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        print(f"  saved {path.name}")

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Version B: Budgeted λ experiment")

    rng_pol = np.random.default_rng(0)
    policies = get_policies(rng_pol)
    policy_names = list(policies.keys())

    results_by_rho = {}

    for rho in RHOS:
        print(f"\n  ρ={rho}: running {len(policies)} policies × {NREPS} reps ...")
        results_by_rho[rho] = run_experiment(rho, policies, CHECKPOINTS)
        plot_recall_vs_budget(
            results_by_rho[rho], policy_names, CHECKPOINTS, rho,
            path=FIGURES / f"budgeted_recall_vs_budget_rho{int(rho*10):02d}.png",
        )

    # Cross-rho comparison at medium budget
    mid_budget = CHECKPOINTS[3]  # 2400
    plot_rho_comparison(
        results_by_rho, policy_names, RHOS, mid_budget,
        path=FIGURES / "budgeted_rho_comparison.png",
    )

    # Fine lambda scan at rho=0 and rho=1
    for rho in [0.0, 1.0]:
        print(f"\n  λ scan at ρ={rho} ({NREPS} reps) ...")
        scan = run_lambda_scan(rho, CHECKPOINTS)
        plot_optimal_lambda(scan, CHECKPOINTS, rho,
                            path=FIGURES / f"budgeted_optimal_lambda_rho{int(rho*10):02d}.png")

    # Summary table
    print(f"\n  Recall@{L} at budget={mid_budget} (median, ρ=0):")
    for name in policy_names:
        med = np.median(results_by_rho[0.0][name][mid_budget])
        print(f"    {name:<22} {med:.4f}")


if __name__ == "__main__":
    main()
