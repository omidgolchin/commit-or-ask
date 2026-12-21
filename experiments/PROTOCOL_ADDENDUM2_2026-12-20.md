# Addendum 2 — matched-calibration control (post-hoc, exploratory)

Written after the frozen run, to diagnose its one disclosed caveat:
the contamination-0 negative control showed an allocated advantage
of -0.19, where ~0 was expected. Script:
`run_sequential_matched_control.py`. Synthetic testbed, same
parameters as the frozen protocol (budget 0.15, cost ratio 20,
propagation 0.5, 3,000 calibration / 6,000 test episodes), five
calibration/test seed pairs per condition.

## Diagnosis

In the frozen run, calibration logs were always generated at
contamination 0.6 while test contamination varied. At test
contamination 0 the allocated policy also asked more often
(0.1335 vs 0.1282 of steps); the extra asks alone account for
roughly the whole -0.19.

## Result (allocated - independent, ask-units per episode)

Calibration contamination matched to test contamination:

| test contamination | mean delta | sd across 5 seeds | mean ask-rate diff |
|---|---|---|---|
| 0.0 | -0.021 | 0.158 | +0.0014 |
| 0.3 | -0.263 | 0.084 | +0.0011 |
| 0.6 | -0.437 | 0.132 | -0.0004 |
| 1.0 | -0.629 | 0.155 | -0.0010 |

Original calibration (always 0.6), same seeds: -0.193 / -0.300 /
-0.437 / -0.658 — the control offset reproduces and disappears
under matched calibration.

## Reading

The negative control now behaves as a control should (~0, seeds on
both sides), and the dose-response is monotone from zero. The
primary condition replicates across seeds at -0.44 (frozen run:
-0.47). This strengthens the mechanism claim; it does not change
its scope: synthetic demonstration, estimates nothing about any
real system. Post-hoc and exploratory — a confirmatory version
would freeze matched calibration and seed count before running.
