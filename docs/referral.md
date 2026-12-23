# Binary screening referral

Screening/triage classifiers commit in two directions with
different error prices: missed positive (disease, failure) vs
false referral. Autonomous diabetic-retinopathy systems commit
refer vs retest at a locked operating point (IDx-DR pivotal
trial: pre-specified sensitivity >85%, specificity >82.5%);
human pathways are tiered grading with arbitration and a
separate ungradable route (NHS diabetic eye screening).
One symmetric cost ratio cannot price this.

```python
from commit_or_ask import ScreeningGate

gate = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                     sensitivity_floor=0.95,
                     quality_threshold=0.5).fit(cal_probs, cal_gold,
                                                quality=cal_quality)
gate.decide(prob, quality=q)   # commit_negative/commit_positive/ask
gate.evaluate(test_probs, test_gold)
```

Two thresholds fitted on calibration minimising declared loss
subject to sensitivity floor / ask capacity; infeasibility
reported and fitted ask-all, never silently relaxed. Ungradable
quality routes to ask regardless of score.

Not a medical device; clears nothing; not for clinical
deployment without your own validation and governance.

Measured 2026-12-23 (`experiments/discipline-expansion-2026-12-23/`,
addendum 3): AI4I failure probabilities (synthetic dataset),
fn=100/fp=5/ask=1, floor 0.95. Calibration sensitivity 95.6% at
37.1% ask; held-out sensitivity **94.2% — floor missed held-out**,
ask 36.6%, loss 0.546. Floors fitted on calibration are not
guarantees; size calibration for the floor's sampling error.
