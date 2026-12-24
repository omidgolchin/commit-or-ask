# Protocol B — sequential damage term on real multi-step traces (FROZEN)

Frozen 2026-12-23, before any outcome (accuracy / loss / contrast)
was computed on the sources below. $0 / CPU only. Nothing pushed,
published or sent. `src/` and `docs/` are not edited by this arm.

Question (same as verification-2026-12-22/sequential-damage.md):
does the `(1 + damage)` factor in the estimated weight
`err * (1 + damage)` add value beyond `err` alone, on real
multi-step data beyond the one feasible testbed already run
(HotpotQA TF-IDF 2-hop, where it added nothing: +0.012
[−0.019, +0.044] at budget 0.15)?

Sign: loss difference in ask-units/episode, treatment − control,
negative is good. Primary contrast everywhere:
`err*(1+damage)` − `err-only`, identical budget-quantile
construction, identical calibration episodes, paired test
episodes, matched ask rates (achieved rates always reported;
a pair differing by >0.5pp ask rate is flagged and read with
that caveat — the priced loss already charges 1 per ask).
Materiality (SESOI, inherited): |delta| ≥ 0.01 ask-units/step
with CI excluding 0 = material; CI inside ±SESOI = negligible;
otherwise inconclusive. Cost ratio 20, ask budget 0.15 primary
(0.10 / 0.25 sensitivity), ask reliability 1.0, flat wrong-step
cost 20 (library `propagation=0.0`, as in the HotpotQA/τ-bench
experiment loss model; library-default propagation=0.5 is a
labelled sensitivity only, since that loss model itself prices
early errors higher and mechanically favours early tilts).

Pre-run inspection disclosed: source sizes/licences/schemas were
checked (web + dataset cards + HF file listing) and ONE Mind2Web
train row was schema-inspected (field names, candidate counts,
attribute keys). No accuracy, damage, or loss number was computed
before this freeze. The 245 MB `scores_all_data.pkl` in the
Mind2Web HF repo is NOT downloaded or loaded (pickle = code);
only JSON/parquet data files, parsed as data in a sandbox
extraction step. Downloaded data lives in /tmp, not the repo.

## Source assessment (feasibility screen, frozen)

Criteria: licence usable for research; n episodes; steps/episode;
per-step candidates/scores present or constructible without
inventing correctness; per-step gold/correctness definable;
ask counterfactual replayable (interactive) or accounting-only.

| Source | Licence | n / steps | Per-step candidates/scores | Per-step gold | Ask replay | Verdict |
|---|---|---|---|---|---|---|
| **Mind2Web train** (human web traces) | CC BY 4.0 (data), MIT (code) | 1,009 tasks, ~7.3 actions/task (2,350 tasks total; test splits password-zipped, not used) | `pos_candidates` + `neg_candidates` per step (~200/step in inspected row); element text in `cleaned_html` by `backend_node_id`; scores constructible by TF-IDF (below) | Yes: pos candidate = gold element; operation recorded | No — recorded pages assume the gold action; accounting-only | **PRIMARY** |
| **τ-bench historical trajectories** | MIT | 1,980 episodes, 153 tasks; write steps mean 1.79/episode (prior run) | None recorded; constructed post-hoc correctness predictor only (prior Exp 2) | Exact gold-action match (mislabels legitimate deviations) | No — accounting-only | **SECONDARY** (err-only ablation was never run there; estimated-vs-independent was +0.205 [−0.051, +0.599]) |
| WebShop | MIT code; scraped product data not covered by that licence | 12,087 instructions, 1.18M products; ~1.6k human demos, no scores | Interactive env, but full data ~2 GB + Java/Pyserini search + spaCy; 1k-product subset is a different, smaller task distribution | Final reward (attribute match) only; per-step correctness (search/click/option) not gold-labelled | In principle, with a built agent; not at $0/CPU in this arm without reimplementing the env | Infeasible here |
| ALFWorld public traces | MIT (TextWorld GPLv2, Fast Downward GPLv3) | 3,553 train games + 274 valid; expert plans, long episodes | No scores; admissible commands constructible in env, but download ~2 GB (incl. MaskRCNN detector), planner/textworld install; TF-IDF agent competence unknown | Expert `high_pddl` plan; gold at a deviated state needs planner replan; many valid action orders mislabelled | In principle interactive | Infeasible here (install/size/agent-competence; correctness ill-defined for navigation steps) |
| ScienceWorld | Apache 2.0 | 30 task types, many variations; gold paths | No scores; valid action-object combos huge; Java/Scala jar via py4j | Gold path only; valid alternatives mislabelled | In principle interactive | Infeasible here (same reasons) |
| AppWorld | Apache 2.0; data in encrypted bundles | 750 tasks, 457 APIs, ~9.5 APIs/task | No traces with scores in the bundle; candidate API scores constructible but arguments/state dominate | Final state tests; per-step correctness not definable without aligning to gold solution | Interactive env, but agent must write code | Infeasible for this contrast |
| BFCL multi-turn | Apache 2.0 | 200 base tasks (+800 variants that copy the base tasks), 3–6 calls/task | Function docs per task; TF-IDF function choice constructible, argument filling is not | Ground-truth call sequence per turn | Scripted user; state checker exists | Feasible in form, n=200 independent episodes = underpowered by construction; not run |
| Published SWE-agent traces (Nebius) | CC BY 4.0 (+ per-repo licences, Llama 3.1 clause) | 80,036 trajectories, avg 31–58 steps, 1.1 GB download | None | Final resolved flag only; no per-step gold/candidates | No | Infeasible: per-step correctness would have to be invented |
| MuSiQue (multi-hop QA) | CC BY 4.0 | 19,938 train / 2,417 dev, 2–4 hops, 20 paragraphs | Constructible TF-IDF retrieval, like HotpotQA | Supporting paragraphs per hop | Yes, oracle-ask interactive | Feasible but NOT a trace source and same mechanism family as the HotpotQA test already run; held as fallback, not primary |
| HotpotQA | — | already run (verification-2026-12-22 R1) | TF-IDF | Yes | Interactive | Done; not repeated |

If the primary constructed signal fails its pre-stated floor
(below), the result is reported as constructed-score failure /
infeasibility with evidence, not retuned. No source is
substituted after seeing outcomes; MuSiQue fallback may only be
invoked if Mind2Web data cannot be obtained/parsed at all, and
that substitution would be labelled a protocol deviation.

## Primary: Mind2Web accounting evaluation

Data: `osunlp/Mind2Web` train split only (1,009 tasks), via the
HF parquet conversion (8 shards, ~854 MB total) or JSON files,
whichever parses in the sandbox; extraction keeps only
`website, domain, annotation_id, confirmed_task, action_reprs`,
and per action `operation, pos_candidates, neg_candidates`
(tag + attributes) plus candidate inner text extracted from
`cleaned_html` by `backend_node_id`. Raw HTML is discarded at
extraction. Test splits are not downloaded (password zip;
train-only also avoids benchmark-test contamination concerns —
this is a mechanism test, not a Mind2Web leaderboard claim).

Episode/step construction (frozen):
- Step = one recorded action. Candidates = first pos candidate
  (gold, index 0) + all neg candidates. Extra pos candidates are
  dropped from the candidate set (count reported) so gold is a
  single index; steps with no pos candidate are dropped (count
  reported) and steps-remaining is recomputed on kept steps.
  Episodes with <2 kept steps are excluded (count reported).
- Candidate text = tag + inner text from cleaned_html
  (descendant text, whitespace-collapsed, truncated to 200
  chars) + attribute values for aria_label, placeholder, title,
  alt, value, name, id, role, type (when present). Class,
  bounding box and backend_node_id are excluded (hash-like /
  positional noise; frozen, not tuned).
- Query text = `confirmed_task` + all previous `action_reprs`
  (gold history — teacher forcing, the standard Mind2Web step
  evaluation; stated limit: a live agent's own wrong history
  would differ).
- Scores = TF-IDF cosine(query, candidate): lowercase
  alphanumeric tokens (length ≥2), vocabulary/IDF fitted on
  calibration-split candidate+query texts only (min df 2),
  sublinear tf (1+log tf), smoothed idf, L2-normalised.
  No learned ranker, no embeddings, no LLM. This is a
  constructed score, not the human's or any agent's confidence.
- Correct = argmax score is the gold candidate (ties keep
  earliest index, matching library `signals`). Equivalent-but-
  unlabelled elements count as wrong (stated mislabel limit,
  same direction as τ-bench gold matching).
- Confidence signal: library `margin`, `score_type="scores"`.

Policies: library `SequentialGate(signal="margin",
cost_ratio=20, propagation=0.0, answer_reliability=1.0,
score_type="scores")` fitted on calibration episodes at each
budget; arms `estimated` (err×(1+damage), damage = library
next-step definition by steps-remaining bucket, floored at 0),
`estimated_error` (err-only), plus `independent`, `allocated`,
`never_ask`, `oracle` as context. Loss/episode = asks×1 +
wrong commits×20 (ask assumed to resolve the step correctly —
accounting assumption, no causal ask effect; recorded later
steps are not repaired, exactly as in τ-bench Exp 2).

Split: cal/test half by task, seeded shuffle (seed 20261223)
over annotation_id-sorted tasks. TF-IDF and gate fitted on cal
only. Intervals: paired bootstrap over test episodes clustered
by website (resample websites with all their test episodes;
2,000 resamples, seed fixed in script), percentile 95%.
Episode-level (unclustered) bootstrap reported as sensitivity.
Also reported: cal err/damage/weights by steps-remaining bucket
with counts, top-1 accuracy and margin AUROC (cal/test),
achieved ask rates per arm, per-episode losses saved to JSON
for independent recomputation.

Signal floor (pre-stated): if test top-1 accuracy < 5% or
margin AUROC for correctness < 0.55, the constructed score is
declared failed and the contrast is reported as gate arithmetic
on a near-chance signal, not evidence about the damage term.
(Chance top-1 at ~200 candidates is ~0.5%, so 5% is 10× chance
but still weak in absolute terms; both numbers are reported
regardless.)

Power: paired SD of the primary contrast and
MDE80 ≈ 2.8 × SD / sqrt(n_test_episodes) (and a website-cluster
effective-n variant) are reported; if MDE80 > SESOI×mean steps,
the arm is labelled pilot/underpowered for material effects and
the interval is the bound. No retuning after seeing the contrast.

Sensitivities (labelled, not primary): budgets 0.10/0.25;
propagation=0.5 loss model; unclustered bootstrap. No other
arms, signals, or text features.

## Secondary: τ-bench err-only ablation (replication + ablation)

Re-download the 4 historical-trajectory JSONs from
sierra-research/tau-bench (MIT, ~52 MB) to /tmp. Replicate
sequential-three Exp 2 construction exactly (frozen protocol
PROTOCOL_2_taubench_observational_2026-12-21.md: write-tool
prefixes, exact name+kwargs gold match, cross-fitted logistic
confidence by task, cal/test split by task seed 20261222,
position-third buckets, reward-based damage, cost 20,
reliability 1) and add the missing `err-only` arm
(weight = err_bucket; identical quantile construction).
Primary budget 0.15, sensitivities 0.10/0.25. Bootstrap
clustered by task_id, 2,000 resamples. Replication check:
estimated−independent at 0.15 against the prior +0.205
[−0.051, +0.599]; any mismatch is reported, not smoothed.
Note the τ-bench damage definition (episode-reward based,
position thirds) differs from the library next-step definition
used on Mind2Web; the two secondaries/primaries are not pooled.
Pilot label inherited: task-level MDE ~0.78 in the prior run.

## Verification

- Independent recomputation script re-derives headline contrasts
  and CIs (same seeds) from saved per-episode losses and checks
  them against results JSON exactly.
- Counts (tasks, steps, dropped steps/pos candidates, candidate
  counts, split sizes) reported from extraction logs.
- Scripts: `extract_mind2web.py` (sandboxed parse),
  `run_mind2web.py`, `run_taubench_ablation.py`,
  `verify_results.py`. Results: `results.json`,
  `per_episode_losses.json`. Report: `REPORT_B.md` with the
  source-assessment table, condition map update vs HotpotQA /
  synthetic dose-response, and limits (accounting-only, teacher
  forcing, constructed TF-IDF score, gold-matching mislabels,
  associational damage, train-split only).

Claim rule: the damage term "adds value on real traces" only if
a primary/secondary contrast is material-negative (SESOI + CI
excluding 0) at matched ask rates with the signal floor passed.
Anything else is inconclusive / negligible / harmful as the
interval says, and the report says so plainly.
