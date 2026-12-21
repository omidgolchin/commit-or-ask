# Experiments: evidence trail

Scripts, frozen protocols, reports and result JSONs behind the
sequential-gate numbers in `../docs/sequential.md`. Data files,
model caches, virtualenvs and per-episode dumps are excluded
(see `.gitignore`); each protocol names its public data source
(HotpotQA validation, CC BY-SA, via the `hotpotqa/hotpot_qa`
dataset; tau-bench historical trajectories from the public
tau-bench repository, located via `TAUBENCH_TRAJECTORIES_DIR`).

- Root: synthetic sequential allocation (protocol, addenda,
  `run_sequential.py`, matched-calibration control, results).
  `sequential_results_v1.json` is the superseded first run,
  retained per the addendum and not claimed.
- `hotpotqa/`: two-hop retrieval, position allocation (failed).
  `run_output.txt` is the first run whose oracle rows the
  addendum discards; `run_output2.txt`/`results.json` are the
  corrected run.
- `sequential-three/`: estimated-weight allocation (worked),
  tau-bench observational accounting (no advantage), MiniLM
  retriever arm. `exp3_output.txt`/`exp3_output2.txt` are partial
  progress logs; `exp3_output3.txt` is the completed run.
- `taubench/`: feasibility assessment for a live multi-step test.

Sign convention: policy − comparator loss difference; negative
is good.
