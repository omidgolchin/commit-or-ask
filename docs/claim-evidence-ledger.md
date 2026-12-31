# Claim–evidence ledger (2026-12-21)

> Internal verification note, kept public for transparency.
> Sign convention: loss differences are policy − comparator;
> negative is good, as in the library.

The load-bearing README numbers listed below, traced to their
sources. This ledger covers the claims in the table -- it is not
a proof that every number in the README was independently
recomputed; rows say how each was checked, and experiment rows
rest on the recorded protocols/reports in `experiments/`.

| Claim | Source | Verification |
|---|---|---|
| Worked example table (ΔL −0.269/−1.898/−11.579, AUROC 0.907, error 12.2%) | `examples/synthetic_example.py` | Re-run 2026-12-21 in fresh venv: exact match to README table |
| Sample size ~750 committed / ~890 total (2% ±1pt, 85% coverage) | `n_for_selective_risk` | Unit-tested; formula in `gate.py` |
| Synthetic sequential: allocated − independent −0.47 [−0.70, −0.23], dose-response −0.19/−0.25/−0.47/−0.80 | `experiments/sequential_results.json`, protocol + addenda | Reproduce primary arm: calibration `make_latent_episodes(3000, seed=20261220)` → `latent_to_episodes(..., contamination=0.6)`, `SequentialGate(cost_ratio=20, propagation=0.5).fit(cal, ask_budget=0.15)`, test `make_latent_episodes(6000, seed=20261221)`, `compare_policies_simulated(..., contamination=0.6, n_boot=2000, seed=7)` → −0.469 [−0.697, −0.231], exact vs stored JSON (re-run 2026-12-21) |
| Simulator estimated − allocated +0.90 [0.61, 1.20] (seed 2; +0.98/+0.72 seeds 3–4), estimated − independent +0.21 [0.050, 0.392] (legacy next-step damage) | Library simulator: calibration seed 1 (3,000 episodes, contamination 0.6), `SequentialGate(cost_ratio=20, damage_estimator="next_step").fit(ask_budget=0.15)`, test seeds 2–4 (6,000 episodes), `n_boot=2000, seed=0` | External review 2026-12-21; disclosed in `docs/sequential.md` as the legacy-estimator result |
| Matched-calibration control −0.02, dose-response −0.02/−0.26/−0.44/−0.63 | `experiments/PROTOCOL_ADDENDUM2_2026-12-20.md` | Post-hoc, labelled as such in docs/sequential.md |
| HotpotQA position allocation +0.093 [−0.018, +0.206] | `experiments/hotpotqa/REPORT_2026-12-21.md` | As recorded in the experiment report (experiment loss model, not the library's; see README disclosure) |
| HotpotQA estimated allocation −0.312 [−0.475, −0.147] (TF-IDF), −0.547 [−0.708, −0.381] (MiniLM) | `experiments/sequential-three/REPORT_1_estimated_weight.md`, `experiments/sequential-three/REPORT_3_minilm.md` | As recorded in the experiment reports (experiment loss model; see README disclosure) |
| tau-bench observational +0.205 [−0.051, +0.599], underpowered | `experiments/sequential-three/REPORT_2_taubench.md` | Accounting only; limits stated in README |
| 98 tests pass | `tests/` | Re-run 2026-12-21 after external-review fixes: 98 passed |
| CLI example report (AUROC 0.835, budget ΔL −1.094 priced at cost ratio 20) | `examples/logged_scores.csv` (synthetic) | Re-run after the checker-defect fix pass: AUROC and budget ΔL unchanged; chosen-ratio row and pricing now stated in the report |
| Damage factor vs err-only (legacy next-step): synthetic dose-response +0.006 at contamination 0 to -0.207 at 2.0; HotpotQA +0.012 [-0.019, +0.044] | `experiments/verification-2026-12-22/sequential-damage.md` + result JSONs | Protocol frozen pre-run in same directory; paired episodes, cluster bootstrap, matched ask rates |
| Adjusted-cumulative damage (default since 2026-12-23) vs err-only: fresh-seed simulator -0.573 at contamination 1.0 / -0.708 at 2.0 (legacy -0.112 / -0.215), c=0 +0.005, pooled confounded +0.018 vs legacy +0.021; MuSiQue +0.046 [-0.055, +0.141] and vs legacy +0.006 [-0.028, +0.041] (pilot precision); HotpotQA +0.001 [-0.015, +0.016]; SE-guarded variant rejected under frozen gate, not shipped | `experiments/sequential-damage-real-2026-12-23/REPORT_C.md` + `REPORT_D.md` (+ result JSONs, `verify_d.py`) | Adoption criteria frozen pre-run in both arms (REPORT_C five criteria, REPORT_D D1-D6); paired episodes, cluster bootstrap, matched ask rates; estimator definition hand-checked in `tests/test_sequential_estimated.py` |
| Temperature: held-out NLL -0.17..-0.90, ECE collapse, no delta_L benefit (4 real sources) | `experiments/verification-2026-12-22/temperature.md` + `temperature_results.json` | Decision rule frozen pre-run; T fitted on calibration half only, paired bootstrap |
| Score-free agreement: AUROC n=10 calibrated 0.861/0.791/0.614/0.688 vs scores 0.879/0.791/0.637/0.677 (BANKING77/AG News/FEVER/HotpotQA); budget delta_L degrades more (tie undershoot); weak text AUROC 0.50-0.53 | `experiments/scorefree-2026-12-22/REPORT.md` + `results.json` | Protocol frozen pre-run; scores hidden, labels resampled, 5 replicates; candidate="first" arm added after first run, disclosed in protocol addendum |
| Set-valued coverage budget delta_L -1.704/-0.953/-0.318 (HotpotQA top-2/BANKING77 top-3/FEVER top-2, ask_budget=0.10 priced at 20, loss=missing), beating random matched-rate each time; set_margin AUROC 0.715 HotpotQA but 0.152/0.451 inverted on saturated NB (BANKING77/FEVER) | `experiments/setvalued-2026-12-22/REPORT.md` + `results.json` | Protocol frozen pre-run; top-k caps at candidate count and default-signal change to coverage disclosed in protocol addenda; exact/any_false distinct-mode evidence only from HotpotQA top-1 any_false secondary arm |
| Perturbation calibration: usable mixed strength 0.10 BANKING77 (AUROC 0.705, budget dL -0.740) / 0.45 AG News (0.673, -0.416); FEVER claim-only no-signal floor (AUROC 0.526-0.558 all strengths) | `experiments/perturbation-2026-12-22/REPORT.md` + `results.json` | Protocol frozen pre-run; deterministic NB argmax label-only, criteria pre-stated (unanimous<0.90, AUROC>=0.60, flip<=0.50, accuracy drop<=0.20); dL split-half point estimate |

| Multisource: disagreeing-subset fused error 0.572 vs 0.063 agreeing; penalised budget delta_L -0.202 [-0.331,-0.077] vs margin-only, AUROC +0.011 | `experiments/multisource-2026-12-22/REPORT.md` + `results.json` | Protocol frozen pre-run; BANKING77 NB + TF-IDF kNN, thresholds frozen, paired bootstrap |
| Staleness: drift sim AUROC +0.025, budget delta_L +0.020 (no gain) at hl=30; no-drift AUROC -0.185; fresh-cal/stale-test ask 70% artefact | `experiments/staleness-2026-12-22/REPORT.md` + `results.json` | Labelled simulation on real BANKING77 scores, NOT a real time-split; protocol frozen pre-run, 20 replicates paired |
| Anomaly: exact dup 100%, jittered 89.0%/72.5%, clean FP 0.8%, boosted-margin detection 2.0%/11.0% (weak) | `experiments/anomaly-2026-12-22/REPORT.md` + `results.json` | Injected gaming on real BANKING77 scores, defaults untuned; v1 failure + representation-only v2 in protocol addendum |

| Multisource extension: penalised budget delta_L diff +0.004 [-0.016,+0.021] AG News, -0.043 [-0.158,+0.067] FEVER (disagreement AUROC 0.403, penalty hurt AUROC -0.050), +0.014 [-0.043,+0.070] HotpotQA -- not demonstrated on any | `experiments/validation-extension-2026-12-22/multisource/REPORT.md` + `results.json` | Same frozen design as BANKING77; paired bootstrap 2000, thresholds frozen |
| Staleness real time splits: drift real (Amazon err 0.046->0.068 flat margin; arXiv 0.175->0.225) but age weighting AUROC -0.071/-0.008, matched-ask dL +0.040/+0.020, permutation ~1/2; Reuters uninformative | `experiments/validation-extension-2026-12-22/staleness/REPORT.md` + `results.json` | Protocol frozen pre-run; Amazon Digital Music + arXiv categories + Reuters-21578, hl a priori, 2000 paired bootstrap, 200 permutations |
| Anomaly extension: clean FP 28.7% AG News (4 cand) / 81.3% FEVER (3) / 1.4% HotpotQA (~9); exact dup 100% all; plausible boosts mostly missed | `experiments/validation-extension-2026-12-22/anomaly/REPORT.md` + `results.json` | Same arms/defaults untuned as BANKING77; injected gaming, seed 20261222 |

| Multisource revival: earned penalty retained BANKING77 -0.202 [-0.326,-0.078], abstained FEVER (cal AUROC 0.418, margin-only exact), null AG News +0.004 / HotpotQA +0.014; reliability weights not demonstrated any dataset; triage top-decile enrichment beat margin only BANKING77, FEVER 0.68x | `experiments/revival-2026-12-22/multisource/REPORT.md` + `results.json` | Protocol frozen pre-run; same test sets/splits/sources as prior runs with prior results known -- guard-behaviour check, NOT independent confirmation; paired bootstrap 2000, verdict/weights/thresholds fixed from calibration |
| Anomaly revival: auto defaults clean FP AG News 0.7% (was 28.7%), FEVER 10.5% (was 81.3%, 10.3% exact floor), HotpotQA 1.3%, BANKING77 0.8%; exact-dup detection 100% all four; near recall HotpotQA sigma=0.001 97.0% (was 11.5%); calibration held-out 1% union met 3/4, FEVER refused; boosted recall not revived | `experiments/revival-2026-12-22/anomaly/REPORT.md` + `results.json` | Protocol frozen pre-run (Amendment 1 synthetic-only); same sources/splits/seeds/arms; calibration chosen on reference split, judged held-out; injected copies of known shape, not adversarial rates |
| Staleness revival: diagnosis monitor on all 3 (missed Amazon helpful recal -0.080, avoided arXiv harmful +0.135); age gate abstained all 3 (gated AUROC = plain, always-weighted worse); alarm arXiv/Reuters, watch-only Amazon miss (error +0.022) | `experiments/revival-2026-12-22/staleness/REPORT.md` + `results.json` | Protocol frozen pre-implementation; same datasets/splits/frozen classifier, judged on future test period; diagnosis/gate/alarm never see test gold (oracle labelled); bootstrap 2000 thresholds fixed |

| Action gate: AI4I delta -0.903 [-1.112,-0.713], wrong 3.92->1.18/100; SECOM delta -0.009 [-0.045,+0.018] ask 1.7% (negative), calibrated ask 99.5%; latency/safety arm 100% stop | `experiments/discipline-expansion-2026-12-23/REPORT.md` + `results.json` | Protocol frozen pre-run + labelled calibration addendum; costs/latency synthetic overlay on real/synthetic labels; AI4I synthetic dataset labelled |
| Screening VoI: superconductivity tau=77K payoff 783.8 vs mean 764.3/ucb 764.5/random 511.9/no-test 433.3; correlated greedy 12.98 < independent 14.41 (negative) | `experiments/discipline-expansion-2026-12-23/REPORT.md` | 20 replicated pools, wide overlapping intervals; correlated arm labelled simulation |

| Audit: incumbent 0.75/0.80 beaten held-out BANKING77 diff -0.41/-0.29, AG News -1.29/-1.20, FEVER -3.32/-2.56 at cost 20, CIs exclude zero (priced asks 54-99/100); queue ties uncertainty uniform costs, heterogeneous 12.88 vs 3.71 vs 1.61 saving/review; no-discrimination abstains; Wilson coverage 0.966 | `experiments/repo-field-2026-12-30/REPORT.md` + results.json | Protocol frozen pre-run in run_validation.py docstring; heterogeneous queue arm labelled amendment after uniform-cost tie; weak NB scalar top1 logs; simulated incumbent logs labelled synthetic |

| Teams wedges: inspection priced 1.94 vs symmetric incumbent 15.22/part (review 92% at cheap-review prices), sigma overconfident abstains ECE 0.123, materials realised 3.61/candidate, queue 4482 vs 1113 expected loss covered heterogeneous costs; tau-bench accounting only, no allocation advantage | `experiments/teams-2026-12-30/REPORT.md` + results.json | Known-truth simulation, calibrated inputs; not deployment evidence; Inspect recipe not live-tested; crepes 0.9.1 live local, MAPIE/netcal unproven |

Unverified / not claimed: any effect on a real deployed system;
downstream-damage weighting benefit on real data (ablated
2026-12-22/23 under both estimators: none demonstrated on
HotpotQA or MuSiQue, point estimates against the term);
live multi-step benefit. These are stated as limits in the
README, not smoothed over.

Partial-use claims are behavioural, not empirical: triage/flags
rank by signal and are labelled suspicion/workload only; no
error-rate or delta_L claim is made without gold, and
`quick_report`'s no-gold path is unit-tested to not emit one.

| Cascade pays when expensive stronger on deferred slice | BANKING77 -0.33, AG News -0.27 vs always-cheap; FEVER weak; weaker-expensive arms negative | experiments/ranked-scenarios-2026-12-26/REPORT.md, rerun run_validation.py |
| Selective regression budget door | concrete -0.12; superconductivity +0.03 harmful; AI4I null | same report |
| Pacing proportional > front-loaded; reserve worse | BANKING77/AG News, synthetic surge overlay labelled | same report |
| Narrowings 2026-12-30: regression guard removes superconductivity harm (+0.030 ungated -> abstain delta 0), concrete unchanged -0.120; discrimination BANKING77 0.877/AG 0.821 earned, FEVER 0.563 with 44% confident-quartile error; HotpotQA damage 0.084 < 0.25 prerequisite | `experiments/narrowing-2026-12-30/REPORT.md` + results.json | Same constructions as ranked-scenarios validation; FEVER claim-only NB |
| Assurance: LTT wrong-commit violation 3.2% at delta=10% (point ceiling 60.2%), CRC mean true 0.0096<=0.01, selective alpha=0.02 certified nothing BANKING77/AG News/FEVER, wrong-commit alpha=0.01 certified all three held-out inside alpha; recalibrator held-out 0.91->0.29 AG, 0.92->0.68 FEVER, BANKING77 CV winner worse than identity held-out | `experiments/assurance-2026-12-30/REPORT.md` + results.json | Known-truth simulation 2000 reps + labelled n=5000 selective amendment; weak NB, half/half split, same alphas all sources |
