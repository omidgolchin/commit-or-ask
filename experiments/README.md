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
  The stored `sequential_results.json` predates 0.5.0 (it has no
  "estimated" fields); every cited arm reruns exactly under 0.5.0
  except the uncited `reliability_0.85` arm (stored allocated -
  independent -0.38 [-0.61, -0.15]; reruns as -0.28 [-0.64, +0.07]).
  `run_sequential.py` now writes `sequential_results_rerun.json`
  so a rerun does not overwrite the committed record.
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
- `scorefree-2026-12-22/`: score-free agreement validation --
  scores hidden on BANKING77/AG News/FEVER/HotpotQA logged
  scores, labels resampled (raw and temperature-calibrated
  softmax), gate on vote shares vs gate on hidden scores.
  Rerun: `python3 run.py` there; needs the logged-score files
  under `real-data-2026-12-22/*/data/` and
  `hotpotqa/data/hop2_cases.json` (gitignored, regenerable via
  those scripts); standard library only.

Sign convention: policy − comparator loss difference; negative
is good.

## How to rerun

The library itself has no dependencies; the experiment scripts do.
Install the library first (`pip install ..` from this folder), then:

- **Synthetic** (`run_sequential.py`,
  `run_sequential_matched_control.py`): standard library only.
  `python run_sequential.py` from this folder.
- **HotpotQA** (`hotpotqa/run_hotpotqa.py`): needs `pyarrow`.
  Download the HotpotQA validation split (CC BY-SA, dataset
  `hotpotqa/hotpot_qa`, distractor setting) as parquet to
  `hotpotqa/data/validation.parquet`, then
  `python hotpotqa/run_hotpotqa.py`.
  `hotpotqa/verify_independent.py` additionally needs `numpy`.
- **Estimated-weight** (`sequential-three/run_exp1.py`): needs
  `pyarrow` and the same `hotpotqa/data/validation.parquet`.
  Run from `sequential-three/`: `python run_exp1.py`.
  `verify_exp1.py` is standard library only, but reads
  `exp1_per_episode.json` (git-ignored), so run `run_exp1.py`
  first to generate it.
- **tau-bench observational** (`sequential-three/run_exp2.py`):
  standard library only. Set `TAUBENCH_TRAJECTORIES_DIR` to a
  checkout of the public tau-bench repository's historical
  trajectories directory, then `python run_exp2.py` from
  `sequential-three/`.
- **MiniLM** (`sequential-three/run_exp3.py`): needs `pyarrow`,
  `numpy`, `onnxruntime` and `tokenizers`, the HotpotQA parquet
  above, and a local MiniLM ONNX model directory pointed to by
  the `MINILM_MODEL_DIR` environment variable (containing the
  model and tokenizer files). Then `python run_exp3.py` from
  `sequential-three/`. Embedding caches are regenerated.

Frozen protocols in each folder state seeds, splits and estimands;
reports state which output files are claimed and which are
superseded.
