# Arm B — sequential damage term on real multi-step traces (2026-12-23)

Protocol frozen first: `PROTOCOL_B.md` in this directory.
Scripts: `extract_mind2web.py`, `run_mind2web.py`,
`diagnose_mind2web.py` (post-hoc diagnostics, labelled),
`run_taubench_ablation.py`, `verify_results.py`.
Results: `results.json`, `per_episode_losses.json`,
`diagnostics_mind2web.json`. $0/CPU. Nothing pushed; `src/` and
`docs/` untouched. Sign: loss difference ask-units/episode,
negative is good. Primary contrast everywhere:
`err*(1+damage)` − `err-only`, matched ask budget, paired test
episodes. SESOI 0.01 ask-units/step (inherited).

## Verdict

**Still no real-data evidence that the `(1+damage)` factor adds
value beyond err-only — and this arm shows two distinct reasons
real traces fail to provide that evidence, which is itself the
result.** (1) On τ-bench, where the err-only ablation had never
been run, the contrast is exactly 0.000 at the primary budget
because measured damage is nearly flat across position buckets
(0.49/0.48/0.54), so the factor cancels. (2) On Mind2Web, the
only long-chain real trace source with per-step candidates and
gold, a $0/CPU constructed TF-IDF score is too weak to test the
term at all: it failed the pre-stated signal floor, and the
primary-budget contrast degenerated to 0 [0, 0] because 19% of
calibration margins tie at exactly 0, swallowing the 0.15 ask
budget in the library's budget-quantile construction. Neither
number is evidence for or against the damage term; both are
bounds on what these sources can show. The synthetic
dose-response (material from contamination 0.6 up) remains the
only positive evidence, HotpotQA the only powered real test
(damage added nothing there), and now τ-bench + Mind2Web
accounting add: flat damage ⇒ no effect by construction, and
weak constructed scores ⇒ no test.

## Source assessment (summary; full table in PROTOCOL_B.md)

Feasible and run: **Mind2Web train** (CC BY 4.0; 1,009 human
web tasks, ~7.7 actions/task, per-step pos/neg candidate
elements + gold; accounting-only, recorded pages assume the
gold action) and **τ-bench historical trajectories** (MIT;
1,980 episodes, mean 1.79 write steps; no recorded scores,
post-hoc constructed confidence; accounting-only).
Assessed infeasible for this contrast at $0/CPU, with evidence:
WebShop (MIT code but scraped data not under that licence;
full data ~2 GB + Java/Pyserini + spaCy; per-step correctness
not gold-labelled, only final attribute reward); ALFWorld
(MIT, ~2 GB download incl. detector, planner/TextWorld install,
expert plan only — gold at deviated states needs replanning,
navigation-step correctness ill-defined, TF-IDF agent
competence unknown); ScienceWorld (Apache 2.0, Java/Scala jar,
gold path only, valid alternatives mislabelled); AppWorld
(Apache 2.0, encrypted bundles, 750 tasks, per-step correctness
not definable, agent must write code); BFCL multi-turn
(Apache 2.0, 200 independent base tasks — underpowered by
construction); published SWE-agent traces, Nebius (CC BY 4.0,
80,036 trajectories, 1.1 GB, avg 31–58 steps, but final
resolved flag only — per-step correctness would have to be
invented, so no fake scores were made). MuSiQue is feasible
interactively but is not a trace source and repeats the
HotpotQA mechanism family; held as fallback, not invoked
(Mind2Web data was obtainable, so invoking it would have been
a protocol deviation).

## Primary: Mind2Web accounting — constructed-score failure

Construction (frozen): train split only via HF parquet shards
(854 MB; the 245 MB `scores_all_data.pkl` was not downloaded or
loaded). Extraction (sandboxed parse): 1,009 tasks, 7,775
actions, 413 actions with no pos candidate dropped, 215
multi-pos actions (3,895 extra pos candidates dropped, first
kept as gold), neg candidates mean 601/step (max 7,066),
candidate inner text found for 74.5% of pos / 85.5% of neg
candidates, 73 websites. Kept: 1,004 episodes ≥2 steps;
cal/test 502/502 by task (seed 20261223); test 3,509 steps,
mean 6.99 steps/episode, mean 620 candidates/step. Scores:
TF-IDF cosine, query = task + gold action history (teacher
forcing), candidate = tag + inner text + frozen attribute
subset, IDF fitted on calibration only (vocab 79,636).
Library `SequentialGate(signal="margin", score_type="scores",
cost_ratio=20, propagation=0)`, loss = asks + 20×wrong commits,
ask assumed to resolve the step (accounting only).

Signal (pre-stated floor: test top-1 ≥5% and margin AUROC
≥0.55): **failed.** Test top-1 accuracy 4.73% (cal 5.59%;
chance at 620 candidates ≈0.16%, so ~29× chance but weak in
absolute terms), margin AUROC 0.529 (cal 0.520). Calibration
error rate ≈0.94 in every steps-remaining bucket — saturated,
so err weights are near-flat too; measured damage is mostly
0–0.08 where buckets have ≥200 steps, with large noisy values
(0.85–1.0) only in tail buckets of 9–28 steps.

Primary budget 0.15: **degenerate.** Achieved ask rate 0.0 for
every policy in calibration and test; all losses = never-ask
133.19/episode; primary contrast 0.0 [0.0, 0.0], paired SD 0.
Mechanism (post-hoc diagnostics, `diagnostics_mind2web.json`):
19.3% of calibration margins tie at exactly 0.0 (top two
candidates with identical TF-IDF score, often identical text —
11–12% of steps have a negative candidate whose text is
identical to the gold's), so the 0.15 budget quantile falls
inside the tie mass, the fitted threshold is 0, and the whole
tie group commits. This is the library's documented ties
behaviour and `fit_info` does report the achieved 0.0 rate —
but it means a user whose margins tie at 0 (discrete or
duplicate-candidate scores) can silently get no asks at all at
budgets below the tie mass. Flagged for the parent; no `src/`
change made in this arm. Budget 0.10 degenerates identically.
Budget 0.25 (above the tie mass; sensitivity only, signal
floor still failed, so gate arithmetic not evidence):
estimated − err-only = −0.038 [−0.324, +0.294] cluster
bootstrap by website, ask rates 0.2360 vs 0.2357 (matched),
losses 103.40 vs 103.44 vs never 133.19. Power there:
MDE80 = 0.44/episode vs SESOI 0.070/episode — pilot/
underpowered for material effects even if the signal had
passed. Gold diagnostics: gold score is 0 on 29% of test
steps, mean gold rank 119 of ~620, gold in top-50 on 44% —
TF-IDF over element text is a weak ranker here (MindAct used
a fine-tuned DeBERTa ranker for this step); a learned ranker
or embeddings would be a different, post-hoc score and was
not substituted after seeing outcomes, per protocol.

## Secondary: τ-bench err-only ablation — exact zero, flat damage

Construction replicates sequential-three Exp 2 exactly; the
only addition is the err-only arm. Replication is exact:
1,980 episodes, 1,542 with write steps, 153 tasks, 2,762 write
steps, step correct rate 64.4%, constructed-confidence AUROC
0.707, cal/test 814/728 episodes (77 test tasks, mean 1.88
write steps), bucket weights [0.53, 0.53, 0.60], and at budget
0.15 never 13.269 / independent 9.444 / position 9.867 /
estimated 9.648, estimated−independent +0.205 [−0.051, +0.599]
— all matching the prior report to the printed precision.

The missing ablation, estimated − err-only (cluster bootstrap
by task, 2,000): budget 0.15 **0.000 [−0.105, +0.107]**, ask
rates identical 0.1636, losses identical 9.648 (different
episodes asked, same total); budget 0.10 −0.029
[−0.119, +0.053], ask 0.1183 vs 0.1191; budget 0.25 +0.080
[+0.001, +0.182], ask 0.2871 vs 0.2885 (that budget's arms
already carried an ask-rate mismatch caveat vs independent in
the prior run). Noisy-ask (reliability 0.85) at 0.15: 0.000
[−0.088, +0.090]. Why zero: calibration err is flat across
position thirds (0.356/0.356/0.388) and reward-based damage is
flat too (0.486/0.482/0.541), so `(1+damage)` multiplies all
buckets by ≈1.5 and cancels in the budget quantile — the
flat-damage prediction from the verification protocol,
confirmed on real traces. Power: MDE80 (cluster bootstrap)
0.15/episode at the primary budget vs SESOI
0.01×1.88 ≈ 0.019/episode — pilot/underpowered for material
effects; the interval [−0.105, +0.107] is the bound, and it
does not exclude material harm or benefit at SESOI scale.
Note the τ-bench damage definition (episode-reward based,
position thirds) differs from the library next-step definition
used on Mind2Web; the two are not pooled.

## Condition-map update

- Helps: strong causal contamination with damage varying by
  position (synthetic only, so far).
- Does ~nothing: flat damage across buckets — now confirmed
  arithmetically on τ-bench real traces (damage ≈0.5 but flat
  ⇒ contrast 0.000), consistent with HotpotQA (damage 0.084,
  small next to a 3.3× err ratio ⇒ +0.012 inconclusive).
- Untestable with weak constructed scores: Mind2Web TF-IDF
  (err saturated ≈0.94, margin AUROC 0.53, 19% zero-margin
  ties). A real-trace test of the term needs either recorded
  candidate scores from a competent agent (none of the
  assessed public trace sources has them) or a learned ranker
  as the constructed score, pre-registered as such.
- Library observation (not a damage result): budget-quantile
  threshold fitting returns ask rate 0 when the budget falls
  inside a zero-margin tie mass larger than the budget;
  `fit_info` reports it, but the failure is silent otherwise.

## Verification and deviations

`verify_results.py` recomputes every headline contrast, CI
(same seeds) and ask rate from `per_episode_losses.json` alone:
all checks passed, including agreement with the library's own
`evaluate_sequential` primary delta on Mind2Web. Deviations
from protocol, none affecting definitions or outcomes:
downloaded data kept in a local cache directory instead of
the system temp directory (512 MB tmpfs filled and truncated downloads; shards
resumed and verified byte-exact against HEAD sizes + PAR1
tails); extraction implementation changed twice for speed
before any outcome was computed (candidate-targeted text,
frozen attribute subset, lxml parser — with-text count matched
the stdlib version exactly on a 170-action profile batch);
`pilot_label` in results.json corrected post-run (original
false was a degenerate MDE=0 artefact; run-script logic
patched and noted in the JSON); diagnostics are post-hoc and
labelled. Data files are not in the repo; re-download:
Mind2Web parquet from
`https://huggingface.co/api/datasets/osunlp/Mind2Web/parquet/default/train/{0..7}.parquet`,
τ-bench trajectories from
`https://raw.githubusercontent.com/sierra-research/tau-bench/main/historical_trajectories/{gpt-4o,sonnet-35-new}-{retail,airline}.json`.
Extraction needs a venv with pyarrow + lxml; run scripts are
stdlib + the library itself.

Limits: accounting-only everywhere (ask assumed to resolve the
step; recorded later steps not repaired; no causal ask
effect); Mind2Web teacher forcing (gold history), train split
only, equivalent-element mislabels, constructed TF-IDF score
that failed its floor; τ-bench post-hoc confidence, exact-gold
mislabels, short write chains, outdated tasks; damage
associational, not causal, in both.
