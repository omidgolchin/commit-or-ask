# Score-free validation protocol (frozen 2026-12-22, before run)

Question: when a system exposes no candidate scores, only repeated
labels, how much of the score-based gate's value survives?

Sources (logged scores from prior real-data runs; data gitignored,
re-downloadable via those run.py scripts):
- BANKING77 top-10 pooled log (cal 1,998 / test 3,080, order as
  written; NB logits, truncated top-10).
- AG News centroid log (7,600; seeded shuffle half/half;
  cosine scores).
- FEVER log (cal 1,499 / test 1,501, order as written; NB logits).
- HotpotQA hop-2 cases (7,405; seeded shuffle half/half;
  TF-IDF scores, 9 candidates).

Score-free simulation: hide the scores. For each case draw
n_samples labels iid from a sampling distribution derived from
the hidden scores, two ways:
(a) raw softmax(scores) -- the stochastic-decoding analogue at
    the model's own scale;
(b) softmax(scores / T), T fitted by fit_temperature on the
    calibration half only -- a calibrated-sampling analogue.
n_samples in {5, 10}; 5 replicates per cell, seeds fixed.
Vote shares -> from_agreement -> Gate(score_type=
"probabilities", signal="margin").

Comparators, same splits: score-based Gate on the hidden scores
(margin; score_type logits for BANKING77/FEVER, "scores" for
AG News/HotpotQA). Note the commit candidate differs: plurality
of samples vs argmax of scores, so error rates differ too --
reported, not hidden.

Metrics per cell (mean over replicates): AUROC (error ranking),
delta_L at cost_ratio=20 and at ask_budget=0.10 (priced at 20),
ask rate, plurality/argmax error rate, unanimous share.
Net delta_L at call_cost_in_asks in {0.01, 0.1, 1.0} via
net_delta_l (extra calls = n_samples - 1 per case).

Weak text signal: text_signals on input text (BANKING77
utterance, AG News article, FEVER claim; test half) --
AUROC of weak_uncertainty and of word count vs argmax error.
Expectation stated in advance: near 0.5; anything above 0.6
would surprise.

No tuning after seeing results; degradation reported as found.
This simulates stochastic resampling, not paraphrase/perturbation
agreement on a live system -- that transfer is unproven here.

Addendum (before any results): HotpotQA cases with a single
candidate get a dummy second candidate scored 1 below the
first, so gate cases have >= 2 candidates; they are never
sampled at any meaningful rate.

Addendum 2 (after first run, disclosed): plurality-as-candidate
inflated error rates vs argmax on FEVER/HotpotQA/AG News, because
sampling flips the commit candidate. Added arm: candidate="first"
-- first sample is the deterministic argmax label (the answer the
pipeline produced), remaining n-1 sampled; gate on agreement
share with the original. This is the paraphrase-check shape.
