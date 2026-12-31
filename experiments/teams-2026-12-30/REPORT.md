# Teams wedges validation (2026-12-30)

Source: repo field study 2 ranked wedges
(`../repo-field-study2-2026-12-30/REPORT.md`). Implementation
`src/commit_or_ask/teams.py`, guide `docs/teams.md`, tests
`tests/test_teams.py` + live crepes `tests/test_live_interop.py`.
Run: `python run_validation.py` -> `results.json`.

## What was built
1. Inspect approver recipe (docs/recipes.md) + `ask_rate_report`;
   tau-bench write-gate accounting on stored Exp2 results.
2. Inspection PASS/REVIEW/REJECT priced band, per-category costs,
   capacity cap with flagged downgrades, incumbent evaluation.
3. Materials pred+sigma adapter, sigma validity check
   (AUROC + ECE earned/abstain), commit/test/reject priced.
4. Embeddable `QueuePolicy`: expected loss per reviewer minute,
   audit slice minutes reserved and separated, hard time cap.
5. Threshold-semantics translation (7 semantics, implied price
   of a confidence cut, guarantee boundaries) + live crepes
   adapter test (crepes 0.9.1, scikit-learn 1.10.0, local venv;
   optional extra `commit-or-ask[interop]`; skips when absent,
   skip = unverified).
6. Intervention-minute budgeting, greedy labelled, unpaid
   interventions refused, safety gate explicitly unpriced.
Plus per-candidate logging schema + roundtrip, detection-log
adapter, human-time caps in inspection/queue/intervention.

## Results (known-truth simulation, labelled)
- Inspection calibrated: priced 1.944/part vs symmetric
  incumbent (0.5, 0.5) 15.22, diff -13.28 [-14.34, -12.16];
  review on 92% of parts at scrap 10/escape 100/review 2 --
  cheap review talking; capacity cap is the control.
  Miscalibrated (p halved) still beats the incumbent
  (1.88 vs 16.33), but that incumbent is degenerate there:
  halved p is always < 0.5, so it equals always-pass, not an
  operating symmetric cut. Priced-miscalibrated (1.88) even
  beats priced-calibrated (1.94) in this draw because halving
  p reviews less at cheap-review prices; neither shows
  calibration is optional.
- Sigma: calibrated earned AUROC 0.924 ECE 0.017; sigma/4
  overconfident abstains ECE 0.123 (AUROC alone would have
  earned -- ECE guard added for this).
- Materials: commit 429 / test 1163 / reject 408, realised
  3.61/candidate; top-200-by-pred false-commit rate 1%.
- Queue: expected loss covered 4482 priced vs 1113
  uncertainty-order under heterogeneous costs, 100-minute cap,
  10 audit minutes. Simulation with cost spread 100x; uniform
  costs tie (earlier audit result).
- Intervention: rate 17.3%, 60/60 minutes, expected failures
  avoided 15.8 at stated uplift 0.9 (assumption, not measured).
- Tau-bench: accounting only. 1,542 episodes, step correct
  64.4%, constructed confidence AUROC 0.707, allocation no
  demonstrated advantage (+0.205 [-0.051, +0.599]). Trajectories
  carry no per-step scores; live priced write gate untested.

## Limits
No real deployed system measured. Simulations verify arithmetic
under calibrated inputs. Inspect recipe not live-tested against
inspect_ai (docs shape only, stated). MAPIE/netcal live installs
still unproven; crepes now live-tested locally, not in CI
(workflow change not pushed through connector).
