# Outer ring validation — 2026-12-31

Label: **synthetic simulation, declared prices, seed 7**
(`results.json`, rerun `run_validation.py`). Expected-loss models exactly as documented in
`docs/outer-ring.md`; this checks the maths behaves and the
policies beat their naive baselines under their own stated
models. It is not field evidence and no external user has run
these doors.

- Ask design (2,000 cases, error=20): designed question mean
  expected loss 2.63 vs always-choose-all 4.00,
  always-confirm 4.43, always-commit 8.66.
- Expert routing (operator/senior/big-model, capacities):
  routed mean expected loss 3.86 vs always-commit 8.66.
- Congestion queue (500 rows, 1,000 reviewer-minutes):
  congestion-priced net gain 1,486.65, shadow price (finite difference)
  0.0895/minute. A fixed-price queue *reports* 1,531.48 only
  because it never charges the congestion surcharge; under
  congestion prices that admission set overstates gain.
  Congestion pricing is honest accounting + a rising bar, not
  a gain-creation device — stated as such in the docs.
- Act-and-correct: priced policy mean realised loss 1.69 vs
  always-commit 8.68 (diff -6.99 [-7.38, -6.59]) and
  always-ask 2.00 (diff -0.31 [-0.37, -0.24]) at declared
  flag=0.1, correction=2, success=0.9.
- Live monitor: false alarm 1/20 same-distribution batches,
  shift detected 20/20 (alpha=0.01 per signal, several
  signals watched, so family-wise false alarms above alpha
  are expected and observed).
