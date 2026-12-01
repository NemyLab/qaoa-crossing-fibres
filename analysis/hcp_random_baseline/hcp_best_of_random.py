"""Best-of-M uniform random baseline for the 30 HCP patches (review point B1).

For every patch, draws M = 10,000 assignments (the QPU shot count) uniformly
(a) over all 2^50 spin configurations and (b) over within-voxel-feasible
configurations (the two candidates of a voxel take opposite spins), keeps the
lowest-energy sample, and records its sign-invariant agreement with the exact
MILP assignment. This is repeated R times per patch; the per-patch mean is the
expected best-of-M random agreement, paired against the observed QPU best
assignment (data/hcp/hcp_subject_level_results.csv).

Inputs (HCP-derived, not redistributed): a directory with one sub-folder per
patch containing real_graph_edges_rcm.csv and real_graph_exact_assignment.csv.

Usage: python hcp_best_of_random.py GRAPH_ROOT RESULTS_CSV OUT_CSV
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

M, R, SEED = 10_000, 200, 20261201


def load_patch(folder: Path):
    edges = pd.read_csv(folder / "real_graph_edges_rcm.csv")
    ex = pd.read_csv(folder / "real_graph_exact_assignment.csv").sort_values("rcm_index")
    n = len(ex)
    fields = ex["field"].to_numpy(float)
    exact = ex["exact_spin_raw"].to_numpy(int)
    i, j = edges["i"].to_numpy(int), edges["j"].to_numpy(int)
    sgn = np.where(edges["edge_type"].to_numpy() == "continuation", -1.0, 1.0)
    w = sgn * edges["weight"].to_numpy(float)
    conf = edges[edges["edge_type"] == "conflict"][["i", "j"]].to_numpy(int)

    def energy(s):
        s = s.astype(float)
        return -(s @ fields) + (s[:, i] * s[:, j]) @ w

    return n, energy, exact, conf


def agreement(s, ref):
    a = np.mean(s == ref, axis=1)
    return np.maximum(a, 1 - a)


def best_of(energy, exact, sampler, rng):
    out = np.empty(R)
    for r in range(R):
        s = sampler(rng)
        e = energy(s)
        out[r] = agreement(s[[np.argmin(e)]], exact)[0]
    return out


def main(root, results_csv, out_csv):
    rng = np.random.default_rng(SEED)
    res = pd.read_csv(results_csv).set_index("patch_id")
    rows = []
    for pid in res.index:
        n, energy, exact, conf = load_patch(Path(root) / pid)
        e_exact = energy(exact[None, :])[0]
        assert abs(e_exact - res.loc[pid, "exact_energy"]) < 1e-6, pid

        def uniform(g):
            return g.choice(np.array([-1, 1], np.int8), size=(M, n))

        def feasible(g):
            s = g.choice(np.array([-1, 1], np.int8), size=(M, n))
            s[:, conf[:, 1]] = -s[:, conf[:, 0]]
            return s

        bu = best_of(energy, exact, uniform, rng)
        bf = best_of(energy, exact, feasible, rng)
        rows.append(dict(patch_id=pid,
                         qpu_best_agreement=res.loc[pid, "best_agreement_with_exact_up_to_sign"],
                         uniform_best_of_10k_mean=bu.mean(), uniform_best_of_10k_sd=bu.std(ddof=1),
                         feasible_best_of_10k_mean=bf.mean(), feasible_best_of_10k_sd=bf.std(ddof=1)))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    def signflip(d):
        d = np.asarray(d)
        obs = abs(d.mean())
        n = len(d)
        g = np.random.default_rng(1)
        signs = g.choice([-1, 1], size=(200_000, n))
        return (np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-12) + 1) / (200_000 + 1)

    for col in ["uniform_best_of_10k_mean", "feasible_best_of_10k_mean"]:
        d = df.qpu_best_agreement - df[col]
        t = stats.ttest_rel(df.qpu_best_agreement, df[col])
        print(f"{col}: baseline {df[col].mean():.3f} (SD {df[col].std(ddof=1):.3f}); "
              f"QPU {df.qpu_best_agreement.mean():.3f}; diff {d.mean():.3f} "
              f"95% CI {d.mean()-stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)):.3f}-"
              f"{d.mean()+stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)):.3f}; "
              f"paired t P={t.pvalue:.2g}; sign-flip P={signflip(d):.2g}; QPU better in {(d>0).sum()}/30")


if __name__ == "__main__":
    main(*sys.argv[1:4])
