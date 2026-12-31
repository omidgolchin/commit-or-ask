# Repo-field-study improvements — validation (2026-12-30)

Protocol in `run_validation.py` docstring, fixed before running;
one labelled amendment (heterogeneous-cost queue arm) after the
first run showed the uniform-cost tie. Results in `results.json`.

## Real sources: incumbent constant vs priced threshold

Scalar log = top1 probability + top-pick correctness, weak
hand-rolled NB (same construction as assurance validation),
cost ratio 20, audit's own calibration/test split (seed 0);
AUROC is calibration-only (checker fix: verdict must not peek
at test labels).

| source | n | AUROC | incumbent | incumbent loss | priced loss | diff [95% CI] | asks/100 inc→priced | wrong/100 inc→priced |
|---|---|---|---|---|---|---|---|---|
| BANKING77 | 3080 | 0.875 | 0.75 | 1.129 | 0.721 | −0.408 [−0.614, −0.223] | 31.1→64.4 | 4.09→0.39 |
| BANKING77 | | | 0.80 | 1.016 | 0.721 | −0.294 [−0.477, −0.116] | 35.3→64.4 | 3.31→0.39 |
| AG News | 7600 | 0.813 | 0.75 | 2.039 | 0.750 | −1.289 [−1.470, −1.107] | 3.4→53.9 | 10.03→1.05 |
| AG News | | | 0.80 | 1.945 | 0.750 | −1.195 [−1.377, −1.017] | 4.5→53.9 | 9.50→1.05 |
| FEVER claim-only | 1000 | 0.598 | 0.75 | 4.388 | 1.068 | −3.320 [−3.988, −2.678] | 62.8→98.8 | 18.80→0.40 |
| FEVER claim-only | | | 0.80 | 3.632 | 1.068 | −2.564 [−3.166, −2.018] | 71.2→98.8 | 14.60→0.40 |

All three verdicts earned. Honest reading: at cost ratio 20 with
saturated NB probabilities the priced threshold sits near 1.0
and asks on 54–99% of cases — the incumbent constants were
priced for a much cheaper error than 20 asks. The audit's value
is exactly that measurement: it states what the constant
implicitly prices, held-out, instead of arguing about the cut.
FEVER earned barely (calibration AUROC 0.598) and the priced gate asks
98.8/100 — near always-ask, correctly reflecting a weak score
at a high error price.

## Simulated incumbent logs (labelled synthetic)

- Kitsune-like verbalised 0–100, incumbent 75: scale detected
  (100), priced threshold 0.94, loss 1.144→0.949,
  CI [−0.363, −0.035].
- Coral-like 0.8 with per-row costs (1 in 20 error_cost 100,
  rest 5): priced 0.767, loss 0.840→0.815, CI [−0.038, −0.012];
  queue top-10 all error_cost 100 — expected-loss ordering
  surfaces the expensive cases first.
- RAG-like score with no discrimination (calibration AUROC 0.530): verdict
  **abstain**, recommendation refuses to price a gate. The
  refusal works on the failure shape it was built for.

## Queue ordering

Uniform costs: expected-loss order **ties uncertainty order
exactly** on all three real sources (13.156 / 7.842 / 10.200
realised saving per review at 10% budget; recency 2.377 /
1.474 / 9.800). Under uniform costs it is a monotone transform
of uncertainty — no gain claimed there.

Amendment, heterogeneous costs (Coral-like, 200 reps, 10%
budget): expected-loss **12.88** vs uncertainty 3.71 vs recency
1.61 realised saving per review. The ordering earns its place
only when error costs differ per case, which is precisely the
moderation/triage shape the field study found.

## Overturn tracking

True overturn rate 0.05, assurance sample n=100, 2000 reps:
Wilson 95% coverage 0.966. Verdicts at alpha=0.02: exceeds
1139, inconclusive 861, within 0 — a 5% band never certifies
against a 2% tolerance at n=100, and usually proves it exceeds.
At alpha=0.10: within 861, inconclusive 1139 — n=100 is often
not enough to certify even a compliant band; label more.

## Negatives kept

- Priced thresholds at cost 20 ask far more than incumbents;
  users whose true price is lower will see the incumbent win,
  and the audit says so (recommendation branch tested).
- Expected-loss queue = uncertainty queue under uniform costs.
- FEVER-scale discrimination (0.598 calibration) earns but barely; the
  confident-quartile error remains the warning that matters.
- No live framework installs tested: HF/LangGraph/FastAPI/
  Label Studio/Argilla/MAPIE/LLMRouter recipes are documented
  shapes, duck-typed, not integration-tested against those
  packages.
