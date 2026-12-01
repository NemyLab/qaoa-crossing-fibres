# Best-of-10,000 random baselines for the 30 HCP patches

`hcp_best_of_random.py` draws 10,000 assignments per patch (the QPU shot count), keeps the
lowest-energy one and measures its sign-invariant agreement with the exact MILP assignment,
repeated 200 times per patch (seed 20261201). Two samplers are used:

* **uniform**: all 2^50 spin configurations (the comparator for "random sampling");
* **feasible**: only configurations in which the two candidates of each voxel have opposite spins.

| | agreement with MILP, mean (SD) | best normalized gap | QPU − sampler (95% CI), paired t P | QPU higher |
|---|---|---|---|---|
| QPU (ibm_aachen) | 0.719 (0.111) | 0.140 | | |
| best of 10,000 uniform | 0.598 (0.007) | 0.451 | +0.121 (0.080 to 0.162), P = 1.7e-6 | 25/30 |
| best of 10,000 feasible | 0.770 (0.020) | 0.094 | −0.051 (−0.093 to −0.009), P = 0.02 | 11/30 |

The QPU beats unconstrained random sampling but not random sampling that already satisfies every
within-voxel conflict, so most of the hardware enrichment comes from the conflict terms. The
same holds on the 15 held-out 90° phantoms at every Figure 5 budget
(`analysis/classical_baselines/qaoa_vs_classical_paired.csv`).

The HCP graphs are derived from HCP data and are not redistributed; run with
`python hcp_best_of_random.py GRAPH_ROOT data/hcp/hcp_subject_level_results.csv OUT_CSV`.
Figure 4 draws both values as reference lines over the MILP column.
