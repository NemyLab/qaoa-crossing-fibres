# Noiseless p = 2 QAOA on the step-19 graphs

Exact noiseless expectation values for p = 1 (frozen Heron angles) and p = 2 on the two
higher-curvature geometries (15 seeds each). Each term of the cost Hamiltonian is evaluated on
its reverse light cone (all nodes within graph distance p), at most 14 qubits here, so the
result is exact for 50-qubit graphs. The p = 2 angles were optimized (Nelder–Mead, four starts)
on the seed-2000 training graphs of both geometries (the seed already reserved for p = 1
calibration) and then applied to the held-out evaluation seeds 2001–2015, none of which was used
for tuning. Optimized angles: γ = (−0.860, 0.494), β = (2.771, 0.728) (`p2_angles.json`).

| held-out seeds 2001–2015 | p = 1 gap | p = 2 gap |
|---|---|---|
| c90_k50 | 0.249 | 0.160 |
| c60_k60 | 0.261 | 0.168 |

Under a global depolarizing approximation, the step-19 hardware run retained about 86% of the
signal at p = 1 (1 − 0.353 = F × (1 − 0.249)). Doubling the depth gives roughly F² ≈ 0.74 and an
expected hardware gap of about 0.38, slightly worse than the measured p = 1 value. p = 2 was
therefore not run on hardware.

Run from the repository root: `python analysis/qaoa_p2_noiseless/p2_lightcone.py analysis/qaoa_p2_noiseless`
(requires networkx).
