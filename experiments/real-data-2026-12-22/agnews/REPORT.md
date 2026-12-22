# commit-or-ask on real data: AG News topic classification

Date: 2026-12-22. Library version 0.5.0 (`src/` layout, zero-dep).
Script: `run.py` (this directory). Machine-readable output:
`results.json`. Generated artefacts (logged scores, queues, reports)
are in `data/`, which is gitignored (`experiments/**/data/`); no
article text appears in any artefact or in this report. Sequential
module: not applicable to single-label topic classification, not
exercised.

## Verdict in one paragraph

The priced gate works on real scores and its headline numbers
reproduce exactly under independent recomputation. On TF-IDF
centroid scores (84.4% held-out accuracy, margin AUROC 0.802), a
cost-ratio-20 gate asks on 57.8/100 cases, cuts wrong commits from
15.6 to 1.8/100, and delta_L = -2.18 [-2.40, -1.97]; a 10% ask
budget still buys delta_L = -0.87 [-0.99, -0.74] at 9.5 asks/100.
Every feature exercised ran. The serious findings are:
(1) `EscalationGate` is mathematically degenerate as priced — in
three price regimes one of ask/escalate is always exactly 0;
(2) `compare_signals` at its default `n_boot=1000` is infeasible at
n=3,800 (pairwise AUROC inside the bootstrap; extrapolated ~19 min
for 4 signals on this machine); (3) several silent-misuse traps
(`context=` string exploding character-per-line, CLI grouped split
by a label-like `group` column, CLI triage dropping `case_id`,
inconsistent `labels` shape across the API).

## Data and model

- Dataset: AG News topic classification, 4 classes
  (World / Sports / Business / Sci/Tech), constructed by Zhang,
  Zhao & LeCun (2015) from the AG corpus. Downloaded 2026-12-22
  from the GitHub raw CSVs the Hugging Face card for
  `fancyzhx/ag_news` originally pointed at
  (`raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{train,test}.csv`).
  Licence: the HF card declares "unknown"; the original AG corpus
  terms are non-commercial research use. Data kept local in
  `data/` only.
- n: train 120,000 (30,000/class), official test 7,600
  (1,900/class) — counts match the HF card exactly.
  SHA-256 train `76a0a2d2…b672e`, test `521465c2…c85699`
  (full hashes in `results.json`).
- Models (sklearn not installed; plain numpy/scipy sparse, $0 CPU):
  primary = TF-IDF centroid, cosine-similarity candidate scores,
  vocab 25,514 (df>=5, train only), sublinear TF. Secondary =
  multinomial Naive Bayes log-joint scores (alpha=0.1), used for
  saturation and cross-model shift probes.
- Accuracy on official test: centroid 0.847 (World .865,
  Sports .951, Business .748, Sci/Tech .826); NB 0.902
  (.894/.980/.841/.893).
- Split discipline: model trained on official train; official test
  halved stratified (seed 20261222) into calibration n=3,800
  (accuracy .851) and held-out n=3,800 (accuracy .844, error
  15.6/100). Thresholds fitted on calibration only.
- Score scales matter and recur below: centroid cosines lie in
  [0.012, 0.345], so softmax margins are tiny (median 0.0081,
  cost-20 threshold 0.00945). NB log-scores span [-1093, -97],
  per-case range up to 295, so softmax margins saturate at ~1.

## Headline numbers (centroid, margin, held-out n=3,800)

AUROC (margin as error detector) 0.802. Always-commit loss at
cost 20 = 3.116/case; always-ask = 1.0.

| door | threshold | asks/100 | wrong/100 | selective risk | delta_L [95% CI] | random-gate loss |
|---|---|---|---|---|---|---|
| cost 5 | 0.00364 | 23.9 | 5.6 | 0.074 | -0.260 [-0.301, -0.220] | 0.832 |
| cost 20 | 0.00945 | 57.8 | 1.8 | 0.042 | -2.180 [-2.400, -1.968] | 1.893 |
| cost 100 | 0.02673 | 97.9 | 0.1 | 0.025 | -14.548 [-15.652, -13.391] | 1.311 |
| budget 10% | 0.00137 | 9.5 | 10.7 | 0.119 | -0.874 [-0.991, -0.744] | 2.915 |
| selective risk <=5% | 0.00649 | 40.7 | 3.2 | 0.054 (misses ceiling on test) | -2.067 [-2.282, -1.867] | 2.256 |
| wrong-commit <=5% | 0.00358 | 23.5 | 5.8 (misses ceiling on test) | 0.075 | -1.728 [-1.915, -1.552] | 2.619 |

Strict 1% targets on calibration: selective-risk<=1% needs
96.1 asks/100 (coverage 3.9%); wrong-commit<=1% needs 73.3/100.
Both "feasible", neither deployable as a mostly-automated router —
`threshold_info` does state the achieved ask rate, but nothing
flags "feasible but absurd".

Independent recomputation (raw scores, no library code): manual
delta_L -2.18, ask rate 0.5779, wrong 1.789/100, rank-based AUROC
0.802348 — all identical to library output.

Answer reliability: evaluating the cost-20 gate at reliability 0.8
without refitting flips delta_L to **+0.132** (the 57.8% ask rate
becomes a liability); refitting at reliability 0.8 asks 22.4/100
and delta_L = -0.761. The library's own warning about this is
well earned.

Signals at cost 20 (`compare_signals`, n_boot=25 — see perf):
raw cosine gap AUROC .803, delta_L -2.188, ask 56.5/100; margin
.802, -2.180, 57.8; entropy .709, -2.112, **96.7 asks/100**;
top1 .756, -1.994, 66.9. Recommendation: none; raw gap and margin
tied (paired advantage -0.008, CI [-0.015, +0.002] at n_boot=25,
so this is inconclusive, not a ranking). Note delta_L alone
rewards ask-almost-everything (entropy, cost-100): ask rate must
always be read beside it. The report table does show both.

NB scores: AUROC .845 (better ranking, better model), cost-20
delta_L -1.396 at 35.6 asks/100, wrong 1.74/100; budget-10%
delta_L -0.859 at 10.4 asks/100. But thresholds are
0.9999999956 (cost 20) and `inf` (cost 100, always ask) —
saturation makes the threshold value meaningless even though the
ranking works. Dividing NB scores by 20 (the temperature fix
`check_scores` suggests) made things slightly worse: AUROC .838,
delta_L -1.366. Multiplying centroid scores by 20 also slightly
worse: AUROC .796, delta_L -2.158 vs -2.180. Temperature guidance
is inconclusive on this data; the unscaled ranking was best.

## Per-feature results

All blocks ran; timings on this shared/throttled CPU (relative
only). Full summaries in `results.json`.

| feature | status | key result | s |
|---|---|---|---|
| Gate fit, all doors (cost 5/20/100, budget, 2 targets) | ok | thresholds above; `threshold_info` achieved rates exact on calibration (budget 10.0/100, undershoot 0) | 13.4 |
| Strict 1% targets | ok | feasible only at 96.1 / 73.3 asks per 100 | 14.3 |
| decide / decide_many / clarify / clarification_question / signals / confidence / to_probabilities / gate.flag | ok | e.g. "World or Business?", probs .2519/.2519, margin 6.0e-06 | 0.01 |
| evaluate (doors, n_boot=1000) | ok | table above; random-gate control beaten at every door | 44.1 |
| evaluate reliability override + grouped bootstrap + refit | ok | override delta_L +0.132; topic-grouped CI [-3.43, -1.00] vs case CI [-2.40, -1.97] | 5.5 |
| risk_coverage / auroc | ok | selective risk .046 @50% coverage, .085 @80%, .156 @100% | 0.10 |
| build_report / markdown_report | ok | readable one-pager; see defects 3, 7, 8 | 9.0 |
| triage (no gold) | ok | top-50 most uncertain are 52% wrong vs 15.6% base | 0.30 |
| flag_cases share=0.2 / below=threshold | ok | flagged 760 (20.0%), error 43.8% flagged vs 8.5% unflagged; basis stated per row | 0.82 |
| review_queue + export csv/jsonl/md, audit=25 | ok | 50 uncertain + 25 audit; no article-text field (join on case_id required) | 0.60 |
| uncertainty_curve | ok | 10% cut = margin 0.00145; quantiles sane | 0.20 |
| quick_report (gold / no-gold / CSV path) | ok | no-gold correctly refuses delta_L; CSV path splits 3800/3800 | 22.8 |
| wrap_predict (gate flag, JSONL sink, read back via from_jsonl) | ok | return unchanged; 200 logged, 59% flagged, 0 log errors | 0.52 |
| ShadowGate (90% outcomes recorded) | ok | would-ask 57.8/100, prevented 470, wasted 1509, delta_L -2.170 on labelled subset | 0.27 |
| EscalationGate (3 price regimes) | runs, degenerate | escalate 0.0 / ask 0.0 / escalate 0.0 — defect 1 | 2.6 |
| compare_signals (+custom raw-gap) | ok at n_boot=25 | no recommendation, margin/raw-gap tied; default n_boot infeasible — defect 2 | 38.1 |
| shift_check: control | ok | no alarm (ask 58.3→57.8/100, AUROC .804→.802) | 25.2 total |
| shift_check: Business+Sci/Tech only | alarm | ask 64.8/100, delta_L -3.36, AUROC .779 | |
| shift_check: shortest-text quartile (<=30 tokens, n=1002) | alarm | ask 67.0/100, AUROC .787 | |
| shift_check: cross-model (centroid threshold on NB scores) | alarm | ask 0.03/100, delta_L 0.000, AUROC .845 — ranking survives, threshold dead | |
| shift_check: small batch n=20 | ok | no alarm + explicit small-batch caveat | |
| group_report by gold topic | ok | Sports: error 4.8% but 49.3 asks/100; Business: error 26.1%, 62.9 asks/100, delta_L -4.07 | 0.13 |
| group_report by length quartile (budget door) | ok | shortest quartile 12.4 asks/100 vs 7.7–9.2 others | |
| check_scores (8 variants) | ok | catches saturated NB, inverted, proba-as-logits, truncation; false-positive on cosines — defect 6 | 0.67 |
| read_logged_scores | ok | 7,600 cases, score roundtrip max err 4.6e-07 (CSV 6dp) | 17.3 total |
| from_topk (top-2) + gate top_k=2 | ok | 181 known-wrong; delta_L -2.188, AUROC .803 (≈ raw-gap signal) | |
| from_dataframe (pandas long format) | ok | 3,800 cases | |
| from_predict_proba (duck-typed centroid) | ok | probabilities gate reproduces logits gate exactly (same threshold/delta_L) | |
| grouped_split (order blocks / by topic) | ok | blocks: 1900/1900, no overlap. By topic: cal={Sci/Tech,Sports}, test={Business,World} | |
| rank_label_next fitted / unfitted | ok | fitted top-10 near threshold: 0/10 actually wrong (n=10, inconclusive) | |
| cost_worksheet 60min/3min | ok | ratio 20; sensitivity 5→80 asks 25.3→98.1/100 on calibration, caveat stated | |
| n_for_selective_risk / n_for_wrong_commit_reduction | ok | 886 total for 2%±1 @85% coverage; 749/arm for 6%→3% | |
| KNOWN_WRONG / unknown gold (20% hidden) | ok | n=3040, 760 excluded, 246 known-wrong, delta_L -2.194 vs -2.180 full | 0.39 |
| numpy array inputs | ok | identical threshold to list fit | 2.4 |
| CLI evaluate/report/triage/curve/version + errors | ok | see defect 5; no-gold evaluate degrades to triage report | 47.8 |

## Ranked defects / friction

1. **EscalationGate cannot ever use all three actions as priced.**
   Ask and escalate losses are confidence-independent constants
   (price + (1-reliability)*cost_ratio), so the cheaper effective
   action dominates at every confidence. Observed: defaults
   (ask 1 reliable, escalate 5 reliable) → escalate_rate 0.0,
   escalate_threshold -inf; ask reliability 0.8 + escalate price 4
   → ask_rate 0.0, thresholds equal; ask reliability 0.95 →
   escalate 0.0. A three-action gate needs something the model
   lacks (ask capacity/budget, confidence-dependent reliability,
   or escalate resolving a different failure class). As shipped,
   the middle action is decoration, and nothing warns about it.
2. **Performance: pairwise AUROC inside bootstraps.**
   `compare_signals` recomputes O(n_wrong*n_right) AUROC per
   bootstrap per signal. One AUROC at n=3,800 took 0.28s here;
   default 4 signals x n_boot=1000 extrapolates to ~1,118s before
   delta_L bootstraps. I ran n_boot=25 (38s) — too few for a
   trustworthy recommendation interval. Same pattern, milder:
   Gate.fit 13.4s (threshold scan), evaluate n_boot=1000 over
   6 rows 44.1s, quick_report 22.8s, CLI block 47.8s. A rank-based
   AUROC (O(n log n)) and vectorised/cached bootstrap losses
   would change the usable n regime. (Timings on throttled shared
   CPU; ratios, not absolutes.)
3. **`context=` string silently explodes.** `markdown_report(...,
   context="one line")` renders one character per line
   (`o`,`n`,`e`,` `,`l`,`i`,…). Docstring says list of lines;
   `docs/api.md` does not state the type, and there is no
   validation. A plain string is the natural first guess.
4. **Inconsistent `labels` shape.** `Gate.decide` wants a flat
   label list; `triage`/`review_queue` want per-case label lists
   and reject flat with `ValueError: labels must align with cases
   (4 vs 10)` — correct but unhelpful (doesn't say per-case).
   `quick_report(labels=LABELS)` silently accepts the flat list
   and ignores it. For fixed-label classification (the common
   case) broadcasting a flat list in triage/queue would remove a
   whole class of friction; I had to build `[LABELS]*3800`.
5. **CLI group semantics + dropped case_id.** With `group`=topic
   in the logged CSV, CLI evaluate grouped-splits by topic:
   calibration on two topics, test on the other two, test error
   19.4/100 vs 14.3/100 for the shuffle split — and the report
   never names which groups landed where, so the reader cannot
   see the split is a topic shift. Grouped split is right for
   batch/cluster groups and a trap for label-like groups; at
   minimum name the groups per side, or warn when group count is
   tiny (here 4). Separately, CLI triage writes queue rows with
   empty `case_id` even though the input CSV has one
   (`read_logged_scores` returns no case ids), so the queue cannot
   be joined back to source cases except by row order.
6. **Score-scale warnings: false positive + no similarity type.**
   Every centroid fit warns: "all scores lie in [0, 1] but
   score_type is 'logits'; if these are probabilities, pass
   score_type='probabilities' or softmax will squash every margin
   toward zero." Cosine similarities legitimately live in [0,1]
   and are not probabilities (rows sum to ~0.32; declaring
   probabilities warns differently). There is no
   `score_type="similarities"` and no way to silence the warning
   per-gate, so it repeats on every fit (9 times in the feature
   blocks of this run alone) and trains users to ignore warnings. Related display
   issue: reports/curve/queue print thresholds/confidences to
   3 decimals, so real cuts 0.00079 and 0.00145 both render
   "0.001" and top queue confidences render "0.000" — the printed
   threshold cannot be reused or compared.
7. **Grouped bootstrap invisible in markdown.** `build_report`
   with topic groups gives delta_L CI [-3.43, -1.00] (4 clusters)
   vs case-bootstrap [-2.40, -1.97], but the markdown never states
   the bootstrap unit or n_groups (only the single-group fallback
   is noted). A reader forwarding the report cannot tell why the
   interval is 3x wider, or that 4 clusters is too few.
8. **Review queue is not self-contained for labelling.** Rows carry
   scores/labels/question/caveat but no case content (by design —
   scores only), so an annotator needs a join the CLI queue can't
   even key (defect 5). Audit rows are appended after the
   uncertain block with their global ranks (2074, 828, 423, …)
   out of order in the export.
9. **Stringly-typed threshold names.** `threshold_name=
   "ask_budget=0.5"` fails with a good message (names use %g
   formatting, lists fitted names), but users must guess
   `"ask_budget=0.1"` / `"selective_risk<=0.05"` exactly. An enum
   or attribute access (`gate.budget_threshold`) would be safer.
10. **Minor:** `wrap_predict(strict=True)` surfaces a raw
    `FileNotFoundError: [Errno 2] No such file or directory:
    '/nonexistent-dir/x.jsonl'` (fine, but sink parent dirs are
    not created); ShadowGate duplicate/unknown id errors are
    clear (`ValueError: duplicate shadow case_id 'dup'; …`,
    `KeyError: "no shadow case with id 'missing'"`); fitting on
    test data is unguarded (documented; threshold moved
    0.00945→0.01044, small here); console script `commit-or-ask`
    is not on PATH in this environment (package not installed —
    CLI exercised via `python -m commit_or_ask.cli`).

## What worked well

- Headline arithmetic is exact under independent recomputation,
  including AUROC and per-100 rates.
- Honest-degradation paths behave as documented: no-gold
  quick_report/CLI refuse to invent delta_L; unknown gold excluded
  and counted; known-wrong counted; small-batch shift caveat;
  compare_signals refuses a recommendation when tied and states
  selection bias; cost_worksheet states its in-sample caveat.
- `check_scores` catches the real traps (saturated NB scale,
  inverted scores "lowest score is right 84% of the time",
  probabilities declared as logits, top-k truncation) with
  actionable messages.
- shift_check alarms exactly where it should (topic, length,
  cross-model) and not on the control; cross-model case shows
  AUROC surviving (.845) while the threshold dies (ask 0.03/100),
  which is the library's stated thesis, demonstrated on real data.
- Adapters agree with each other: predict_proba gate = logits
  gate exactly; top-2 gate ≈ raw-gap signal; CSV roundtrip error
  only from my 6-decimal formatting.
- Error messages for unfitted ratio / unknown threshold / missing
  flag cut / CLI bad budget and missing file are precise and
  state the fitted alternatives.

## Inconclusive / not established

- Signal ranking margin vs raw cosine gap: tied at n_boot=25;
  default-n_boot comparison infeasible here (defect 2). Entropy's
  delta_L at 96.7% ask rate is not evidence entropy is a good
  signal; it is evidence asking is cheap at cost 20 with 15.6%
  base error.
- Temperature scaling (centroid x20, NB /20): both slightly worse
  here; one dataset, one factor each — no general guidance.
- `rank_label_next` fitted top-10 contained 0 errors; whether
  near-threshold labelling beats uncertain-first labelling is
  untested by this design.
- Grouped bootstrap with 4 topic clusters is a mechanics check
  only; AG News has no natural batch metadata, so order-block
  grouped_split and topic group_report are stand-ins.
- Centroid is a weak model (84.7% vs NB 90.2%, vs ~94% for
  transformer fine-tunes reported elsewhere). Gate economics at
  cost 20 are dominated by the high base error; a stronger model
  would ask less. Conclusions about the library's mechanics
  transfer; the specific ask rates do not.
- Runtime numbers are from a throttled shared CPU (script wall
  ~5 min, user ~1.5 min); treat as relative.

## Reproduce

```bash
cd experiments/real-data-2026-12-22/agnews
python3 run.py   # downloads data/ if missing; writes results.json
```

Requires numpy + scipy + pandas (adapters block); no sklearn.
`REPORT.md` is written from `results.json` and is not regenerated
by the script. Nothing in `src/`, `tests/`, `README.md` or
`docs/` was modified.
