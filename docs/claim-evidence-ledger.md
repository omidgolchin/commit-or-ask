# Claim–evidence ledger (2026-12-21)

The load-bearing README numbers listed below, traced to their
sources. This ledger covers the claims in the table -- it is not
a proof that every number in the README was independently
recomputed; rows say how each was checked, and experiment rows
rest on the recorded protocols/reports in `experiments/`.

| Claim | Source | Verification |
|---|---|---|
| Worked example table (ΔL −0.269/−1.898/−11.579, AUROC 0.907, error 12.2%) | `examples/synthetic_example.py` | Re-run 2026-12-21 in fresh venv: exact match to README table |
| Sample size ~750 committed / ~890 total (2% ±1pt, 85% coverage) | `n_for_selective_risk` | Unit-tested; formula in `gate.py` |
| Synthetic sequential: allocated − independent 0.47 [0.23, 0.70], dose-response 0.19/0.25/0.47/0.80 | `experiments/sequential_results.json`, protocol + addenda | Reported from frozen run as recorded in experiment reports; not recomputed for this ledger |
| Matched-calibration control 0.02, dose-response 0.02/0.26/0.44/0.63 | `experiments/PROTOCOL_ADDENDUM2_2026-12-20.md` | Post-hoc, labelled as such in README |
| HotpotQA position allocation +0.093 [−0.018, +0.206] | `experiments/hotpotqa/REPORT_2026-12-21.md` | As recorded in the experiment report (experiment loss model, not the library's; see README disclosure) |
| HotpotQA estimated allocation −0.312 [−0.475, −0.147] (TF-IDF), −0.547 [−0.708, −0.381] (MiniLM) | `experiments/sequential-three/REPORT_1/3` | As recorded in the experiment reports (experiment loss model; see README disclosure) |
| tau-bench observational +0.205 [−0.051, +0.599], underpowered | `experiments/sequential-three/REPORT_2_taubench.md` | Accounting only; limits stated in README |
| 94 tests pass (80 after checker-defect pass + 14 partial-use) | `tests/` | Re-run 2026-12-21 after partial-use modes: 94 passed |
| CLI example report (AUROC 0.835, budget ΔL −1.094 priced at cost ratio 20) | `examples/logged_scores.csv` (synthetic) | Re-run after the checker-defect fix pass: AUROC and budget ΔL unchanged; chosen-ratio row and pricing now stated in the report |

Unverified / not claimed: any effect on a real deployed system;
downstream-damage weighting on real data; live multi-step benefit.
These are stated as limits in the README, not smoothed over.

Partial-use claims are behavioural, not empirical: triage/flags
rank by signal and are labelled suspicion/workload only; no
error-rate or delta_L claim is made without gold, and
`quick_report`'s no-gold path is unit-tested to not emit one.
