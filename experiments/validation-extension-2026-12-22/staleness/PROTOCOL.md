# Staleness validation on real time-split data — protocol (frozen 2026-12-22, before run)

Question: on real timestamped data, with a classifier trained on an
old period and never retrained, (1) does error rise with case age
(time since the training period ended) while margin does not see
it, and (2) does `age_weighted_cases` (or per-age recalibration)
improve the gate at a matched ask rate, or does it repeat the
simulation's pattern (AUROC gain, no budget-door gain, large
no-drift cost)?

This complements `experiments/staleness-2026-12-22/`, which is a
labelled simulation on BANKING77 scores (hl=30: AUROC +0.025 under
simulated drift, budget delta_L +0.020 = no gain, no-drift AUROC
-0.185). Here ages and drift are observed, not simulated. No
timestamps are invented for any dataset; datasets without real
per-case timestamps are not used.

Design choices below were made from dataset metadata only (date
ranges, label counts per period, file sizes, API totals) before any
classifier was trained or any outcome looked at. No tuning after
seeing results; negatives are reported as-is.

## Datasets investigated

| candidate | verdict | reason |
|---|---|---|
| Amazon reviews 2023, Digital_Music (McAuley Lab) | **use, primary** | 26 MB jsonl.gz, per-review `timestamp` + `rating`, 1997-2023, 130,434 reviews. Long span, real product/language/rating-norm drift. |
| arXiv abstracts | **use, primary** | Per-paper v1 submission date + primary category. The export.arxiv.org API rate-limited this VM (HTTP 429 despite 3 s spacing, checked 2026-12-22), so papers are sampled from the HF `librarian-bots/arxiv-metadata-snapshot` (CC0) via the datasets-server `/filter` endpoint instead of downloading its 2.7 GB parquet. Balanced-by-design sampling (see below) removes label-prior drift; stated as a caveat. |
| Reuters-21578 (UCI zip) | **use, secondary** | 7.8 MB, per-story DATE + TOPICS, 1987. Dates are a collection artefact (single-topic stories fall in Feb/Mar/Apr/Jun/Oct only), horizon is months; kept as a short-horizon third split, not pooled with the primaries. |
| 20 Newsgroups (qwone tarballs) | reject | `20news-18828` strips Date headers. `20news-19997` keeps them, but 18,377/19,996 posts are April 1993 and the May tail (1,602 posts) contains only 8 of 20 groups (500 soc.religion.christian) — a newest-period test set would be missing 12 classes. An April-only split has a horizon of days and heavy thread continuity. Not a credible staleness test. |
| AG News | reject | Accessible CSVs (the ones already in this repo) carry no per-article dates. Original corpus dates not obtainable as a clean public download from this VM. |
| FEVER / HotpotQA / BANKING77 | reject | No per-case timestamps; faking them is exactly what this extension exists to avoid. |

Downloads total < 100 MB, into `staleness/data/` (covered by the
repo `.gitignore` pattern `experiments/**/data/`). `run.py`
downloads only what is missing and reuses the cache, so reruns are
offline except for a cold arXiv cache.

## Common design (all datasets)

- **Frozen classifier.** Multinomial logistic regression on
  sublinear TF-IDF, plain numpy/scipy (no sklearn on this VM):
  tokens `[a-z][a-z0-9]{2,}` lowercased; vocabulary = terms with
  document frequency >= 5 in the training period, capped at
  12,000 by df (ties alphabetical); idf = log((1+n_train)/(1+df))+1;
  rows L2-normalised. Objective: sum NLL + (1/2)||W||^2 (the
  sklearn C=1 analogue), intercept unregularised, no class
  weights, L-BFGS-B, max 300 iterations. Trained once on the old
  period; calibration and test cases are scored by that frozen
  model. Scores fed to the library are softmax probabilities.
- **Periods.** Train (old) -> cal_fresh (immediately after train)
  -> cal_age (later, spanning a range of ages) -> test (newest).
  Gap periods between cal_fresh/cal_age/test are unused, to
  separate ages. Exact dates per dataset below.
- **Age.** age(case) = (case date - reference date) in the
  dataset's unit, reference = day after the training period ends.
  So cal_fresh ages are ~0-1 unit, cal_age intermediate, test
  oldest. Age is therefore calendar time since training, the
  real-data analogue of context age; it cannot overlap between
  calibration and test (see per-age recalibration caveat).
- **Half-life, chosen a priori.** Primary half-life =
  0.5 x median test age (dates only, computed in code; this
  mirrors the simulation, where hl=30d against median age 60d).
  Sensitivity half-lives 0.5x and 2x primary. No half-life is
  selected from results. Note the offset: every test case is
  already old, so weights vary by roughly a factor of two across
  the test period rather than from 1 to ~0 as in the simulation.
- **Arms** (Gate(signal="margin", score_type="probabilities",
  cost_ratio=20), ask_budget=0.10; both doors reported, budget
  door primary, cost-20 secondary):
  - **A. Age-labelled calibration.** Calibrate on cal_age.
    Plain: fit/evaluate unweighted. Weighted: fit on
    `age_weighted_cases(cal_age, cal ages, hl)`, evaluate on
    weighted test. Ask rates are reported, not assumed matched:
    test ages extrapolate beyond cal ages, so weighted test
    margins shrink further than weighted cal margins and the
    budget door may over-ask even here.
  - **B. Fresh calibration, stale deployment** (mirrors the
    simulation). Calibrate on cal_fresh with cal ages treated as
    0 for the transform (fit unweighted); weighted arm transforms
    only the test side. Expected ask-rate artefact; reported
    with achieved ask rates, never read as a budget improvement.
  - **B-consistent** (secondary). Like B, but cal_fresh is
    weighted by its actual (small) ages — the library's advised
    usage. Prices how much of B's artefact consistent transform
    removes.
  - **Per-age recalibration** (secondary, in A). Plain margins;
    age bins = quartiles of cal_age ages; a budget-0.10 margin
    threshold fitted per bin on cal_age; test cases (all older
    than every cal bin) get the oldest bin's threshold. This is
    extrapolation, labelled as such: with calendar age, a
    calibration set cannot span test ages, unlike the simulation.
  - **Matched-ask ranking diagnostic** (primary for the ranking
    question). Exactly the lowest-margin 10% of test cases asked,
    plain vs weighted (hl primary), delta_L priced at cost 20
    (ask loss 1, wrong commit 20, delta vs always-commit, the
    library's definition). Thresholds are test quantiles, so this
    is a ranking comparison, not a deployable gate.
- **Metrics.** Per arm: AUROC (margin ranking of errors), error
  rate, delta_L + ask rate at both doors, degeneracy flags.
  Headline diffs are weighted-minus-plain (negative delta_L diff
  = weighting saves loss) with paired bootstrap CIs: 2,000
  resamples of test cases, seed 20261222, thresholds held fixed
  (calibration uncertainty not included; stated in the report).
  AUROC diff and matched-ask delta_L diff get the same paired
  bootstrap. Also: error/margin by period (cal_fresh, cal_age,
  test, and test by year where applicable), `age_report` on all
  post-train labelled cases (cal_fresh+cal_age+test) with
  predeclared age-bin edges per dataset, test-only age_report in
  results.json, and `stale_triage` vs plain `triage` top-10%
  error on test.
- **Age-permutation control** (the real-data stand-in for the
  simulation's no-drift control, which is impossible here: drift
  either happened or it did not). 200 permutations of test ages
  (seed 20261223), recomputing AUROC diff and matched-ask
  delta_L diff; and for scenario A's budget door, 200 joint
  permutations of cal_age and test ages. This prices the false
  assumption on the real margins/errors: if age carries no error
  information beyond margin, permuted weighting should damage
  ranking about as much as real weighting does; if real age
  helps, the observed diff should sit in the tail of the
  permutation distribution. Reported as mean/sd of permuted
  diffs and the fraction at least as favourable as observed.

## Per-dataset specifics

### Amazon Digital Music reviews (primary)
- Source: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Digital_Music.jsonl.gz`
  (McAuley Lab Amazon Reviews 2023). Text = title + review text.
  Label: binary sentiment, rating >= 4 positive, rating <= 2
  negative, rating 3 dropped (predeclared). Cases with < 3 tokens
  dropped. Natural label prior retained (rating inflation over
  time is part of the real drift).
- Periods (UTC, by review timestamp): train 2008-2012,
  cal_fresh 2013, cal_age 2015-2018, test 2020-2023 (2014, 2019
  unused gaps; 2023 is a partial year in the source).
- Caps by systematic subsampling in timestamp order (every k-th
  case, preserves time/label mix): train 12,000, cal_fresh 6,000,
  cal_age 8,000, test 8,000.
- Reference 2013-01-01, age unit years (days/365.25).
  age_report bin edges (years): [0, 1, 2, 4, 6, 8, 11.5].

### arXiv abstracts (primary)
- Source: HF datasets-server `/filter` on
  `librarian-bots/arxiv-metadata-snapshot`, per category-year:
  `where = (categories = '<cat>' OR categories LIKE '<cat> %')
  AND id LIKE '<YY>%'` (first listed category = primary; the
  YYMM id prefix = submission year-month). First a length=1
  query for `num_rows_total`, then length=100 pages at offsets
  0, (total-100)/2, total-100 (start/middle/end of the
  category-year in dataset order), deduplicated by id, sorted
  by v1 submission date (`versions[0].created`, the case date),
  systematic subsample to the per-cell cap. Retries with
  backoff on HTTP 429/503 (observed intermittently). Sampled
  rows cached in `data/arxiv_cache.jsonl`; a cold-cache rerun
  re-queries and may draw a slightly different sample if the
  snapshot has been updated — the cache is the record of this
  run. Text = title + abstract. Label = primary category, as
  listed in the current snapshot (taxonomy revisions since
  submission are not undone; stated as a caveat).
- Categories: cs.AI, cs.CL, cs.CV, cs.LG. Metadata check before
  the run: smallest training cell probed (cs.AI 2012) has 681
  primary-category papers, cs.LG 2012 has 783 — both above the
  250 cap, so no replacement category is needed.
- Periods: train 2012-2015, cal_fresh 2016, cal_age 2017-2020,
  test 2021-2024. Per category-year caps: train 250, cal_fresh
  250, cal_age 200, test 250. Classes are balanced in every
  period by design: label-prior drift is removed, terminology /
  topic drift within category is what remains.
- Known sampling bias, stated not hidden: start/middle/end
  pages of a category-year are a systematic slice, not a random
  sample; seasonal/conference cycles may bias it. Age variation
  across years — the variable under test — is preserved.
- Reference 2016-01-01, age unit years.
  age_report bin edges (years): [0, 1, 2, 4, 6, 9.5].

### Reuters-21578 (secondary, short horizon)
- Source: UCI zip `reuters+21578+text+categorization+collection.zip`,
  SGML stories. Single-topic stories only, top-8 topics by corpus
  count (earn, acq, crude, trade, money-fx, interest,
  money-supply, ship). Text = title + body; cases with < 10
  tokens dropped.
- Periods (story DATE): train Mar 1987, cal_fresh Apr 1987,
  cal_age Jun 1987, test Oct 1987. Feb 1987 excluded (tiny,
  pre-train); May/Jul-Sep have no single-topic stories in the
  corpus. No caps.
- Reference 1987-04-01, age unit months (days/30.4375).
  age_report bin edges (months): [0, 1, 2, 3, 6, 7.5].

## Expectations stated in advance

- Error rate rises from cal_fresh to cal_age to test on the two
  primary datasets (real drift over 5-10 years); mean margin
  falls less, or not at all (confident-but-stale signature).
  Reuters over 7 months: smaller or no rise.
- Age weighting improves AUROC where error genuinely rises with
  age within the test period, but — per the simulation lesson —
  matched-ask delta_L may still not improve: AUROC gains need
  not land in the asked decile, and the pre-chosen half-life may
  be too aggressive or too weak for the real drift rate.
- Scenario B over-asks (ask-rate artefact), B-consistent less;
  scenario A may also over-ask somewhat because test ages
  extrapolate beyond calibration ages.
- Permutation control: permuted-age weighting damages AUROC
  (negative mean diff); the observed diff is favourable relative
  to permutations only if real age carries error information.
- Cost-20 door may degenerate toward always-ask where error
  rates are high (Amazon binary sentiment especially); if so it
  is reported as pricing always-asking, not signal quality.

Whatever comes out is reported, including if age weighting loses
everywhere on real data — that would bound the simulation's
mechanism to deployments whose drift is faster / more
age-concentrated than these corpora.

## Amendments / deviations (recorded during the run, 2026-12-22)

- Implementation only: arXiv category-year cells are fetched
  with 4 parallel workers and each finished cell is appended to
  `data/arxiv_cache.jsonl` so an interrupted run resumes;
  per-cell sampling is unchanged. (Sequential fetching hit
  intermittent HTTP 503s with backoff and was too slow.)
- The metadata check above probed cs.AI/cs.LG 2012 cell sizes
  but not cs.CL: cs.CL primary-category totals are 147 (2012)
  and 216 (2013), below the 250 cap. Those cells are kept
  whole; arXiv classes are therefore near-balanced rather than
  exactly balanced in the training period. No replacement
  category (the protocol's replacement rule was for a category
  that cannot fill its cells at all; cs.CL fills later years).
- arXiv period assignment: ids encode announcement month, not
  submission month — 315/12,063 sampled papers have a v1 date in
  the December (once, November 2015 for a 2017 id) before their
  id year, which produced negative ages. Period is therefore
  assigned by actual v1 submission year (train 2012-2015,
  cal_fresh 2016, cal_age 2017-2020, test 2021-2024); sampled
  cases whose v1 year falls in no period are dropped and
  counted in results.json. This keeps the split a clean time
  split; per-cell caps become approximate.
