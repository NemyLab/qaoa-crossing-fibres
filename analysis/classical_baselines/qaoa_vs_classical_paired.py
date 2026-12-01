"""Paired per-budget comparison of hardware QAOA with the Figure 5 controls (review point B2),
plus a within-voxel-feasible uniform sampler (review point B1).

Input: data/classical/figure5_results_by_seed_budget.csv (per-seed means over 100 resampled
trials; the source of Figure 5). For each budget and comparator, the 15 per-seed differences
QAOA minus comparator are tested with an exact two-sided sign-flip test (all 2^15 sign patterns)
and summarised with a t-based 95% CI; Holm adjustment across the six budgets per comparator.
The feasible sampler draws B assignments in which the two candidates of every voxel have
opposite spins (25 free bits) and keeps the lowest energy (100 repeats per seed and budget).

Usage (repository root): python analysis/classical_baselines/qaoa_vs_classical_paired.py OUT_CSV
"""
import itertools, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src/phantom"); sys.path.insert(0, "src/qaoa")
from step5_curved_signal_graph import build_curved_signal_graph, exact_milp
from step9_common import energy_batch

BUDGETS = [100, 256, 500, 1000, 2000, 5000]
SEEDS = list(range(2001, 2016))
SIGNS = np.array(list(itertools.product([-1, 1], repeat=15)))


def signflip(d):
    d = np.asarray(d, float)
    return float(np.mean(np.abs(SIGNS @ d) >= abs(d.sum()) - 1e-12))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1, run)
    return adj


def feasible_best_gaps(repeats=100, seed=20261201):
    rng = np.random.default_rng(seed); out = {}
    for s in SEEDS:
        g, _ = build_curved_signal_graph(grid_size=5, n_gradients=60, snr=10.0, b_value=2000.0,
            geometry="curved_90", fraction_mode="imbalanced", degree_cap=3, conflict_weight=1.0,
            anchor_weight=0.35, sigma_orientation_deg=18.0, sigma_displacement_deg=22.0,
            minimum_continuation_weight=0.01, seed=s)
        _, e0, _ = exact_milp(g)
        conf = g.edges[g.edges.edge_type == "conflict"][["i", "j"]].to_numpy(int)
        for b in BUDGETS:
            gaps = []
            for _ in range(repeats):
                x = rng.choice(np.array([-1, 1], np.int8), size=(b, g.n_nodes))
                x[:, conf[:, 1]] = -x[:, conf[:, 0]]
                gaps.append(1 - energy_batch(g, x).min() / e0)
            out[(s, b)] = np.mean(gaps)
    return out


def main(out_csv):
    d = pd.read_csv("data/classical/figure5_results_by_seed_budget.csv")
    piv = d.pivot_table(index=["seed", "budget"], columns="method", values="mean_best_gap")
    fe = feasible_best_gaps()
    piv["uniform_feasible"] = [fe[k] for k in piv.index]
    rows = []
    for comp in ["uniform_random", "uniform_feasible", "greedy_first_improvement",
                 "greedy_best_improvement", "simulated_annealing_tuned"]:
        block = []
        for b in BUDGETS:
            x = piv.xs(b, level="budget")
            diff = (x["qpu_hardware_calibrated"] - x[comp]).to_numpy()
            se = diff.std(ddof=1) / np.sqrt(len(diff)); tq = stats.t.ppf(0.975, len(diff) - 1)
            block.append(dict(comparator=comp, budget=b, qaoa_mean=x["qpu_hardware_calibrated"].mean(),
                comparator_mean=x[comp].mean(), mean_diff_qaoa_minus_comp=diff.mean(),
                ci95_low=diff.mean() - tq * se, ci95_high=diff.mean() + tq * se,
                qaoa_better_n=int((diff < 0).sum()), p_signflip=signflip(diff)))
        p = holm([r["p_signflip"] for r in block])
        for r, q in zip(block, p): r["p_holm_across_budgets"] = q
        rows += block
    out = pd.DataFrame(rows); out.to_csv(out_csv, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
