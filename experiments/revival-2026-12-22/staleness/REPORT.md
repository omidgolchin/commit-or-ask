# Staleness revival validation (2026-12-22)

Protocol frozen in PROTOCOL.md before implementation/validation. Same datasets, splits, frozen classifier and cached data as `experiments/validation-extension-2026-12-22/staleness/` (Amazon Digital Music, arXiv abstracts, Reuters-21578; train / cal_fresh / cal_age / test). Primary half-life = 0.5 x median test age, ask_budget=0.10, cost_ratio=20. Diagnosis/gate/alarm never see test gold; test is the future period they are judged on (oracle gate inside test is labelled as such). Bootstrap: 2,000 paired test resamples, thresholds fixed.

## Headline

| dataset | (a) diagnosis -> schedule, sufficient_n | test recal-vs-stale dL (ask stale -> recal) | (b) gate from cal_age | test AUROC plain / always-weighted / gated | (c) alarm cal_fresh->test (error diff, gold only) |
|---|---|---|---|---|---|
| amazon_digital_music | no_level_shift_detected -> monitor, 865 (analytic_floor) | -0.080 [-0.112, -0.050] (0.114 -> 0.139) | abstain ['no_within_window_gradient', 'no_measured_benefit'] | 0.921 / 0.850 / 0.921 | watch (KS 0.085, ask diff +0.014; error diff +0.022) |
| arxiv_abstracts | no_level_shift_detected -> monitor, 865 (analytic_floor) | +0.135 [+0.086, +0.187] (0.144 -> 0.129) | abstain ['no_within_window_gradient', 'no_measured_benefit'] | 0.764 / 0.756 / 0.764 | alarm (KS 0.142, ask diff +0.045; error diff +0.050) |
| reuters21578 | no_level_shift_detected -> monitor, 865 (analytic_floor) | -0.097 [-0.223, +0.000] (0.083 -> 0.111) | abstain ['no_within_window_gradient', 'no_measured_benefit'] | 0.965 / 0.965 / 0.965 | alarm (KS 0.250, ask diff -0.017; error diff -0.003) |

## Verdict (read with the per-dataset tables)

- **amazon_digital_music**: diagnosis no_level_shift_detected (monitor; triggers []), schedule monitor, sufficient_n 865 (analytic_floor, reachable with cal_age: True). Test recalibration delta_L diff -0.080, ask 0.114 -> 0.139. Gate abstain (failed ['no_within_window_gradient', 'no_measured_benefit']; within-cal_age gradient +0.018, matched-ask diff +0.112, permutation p=0.323). Alarm cal_fresh->test: watch (KS 0.085) while gold error diff was +0.022. Learning-curve check at m=865: test ask 0.140 (sd 0.017) vs full-cal_age ask 0.139, delta_L -0.873 vs -0.869.
- **arxiv_abstracts**: diagnosis no_level_shift_detected (monitor; triggers []), schedule monitor, sufficient_n 865 (analytic_floor, reachable with cal_age: True). Test recalibration delta_L diff +0.135, ask 0.144 -> 0.129. Gate abstain (failed ['no_within_window_gradient', 'no_measured_benefit']; within-cal_age gradient +0.015, matched-ask diff -0.037, permutation p=0.259). Alarm cal_fresh->test: alarm (KS 0.142) while gold error diff was +0.050. Learning-curve check at m=865: test ask 0.128 (sd 0.009) vs full-cal_age ask 0.129, delta_L -1.217 vs -1.223.
- **reuters21578**: diagnosis no_level_shift_detected (monitor; triggers []), schedule monitor, sufficient_n 865 (analytic_floor, reachable with cal_age: False). Test recalibration delta_L diff -0.097, ask 0.083 -> 0.111. Gate abstain (failed ['no_within_window_gradient', 'no_measured_benefit']; within-cal_age gradient -0.012, matched-ask diff +0.000, permutation p=0.975). Alarm cal_fresh->test: alarm (KS 0.250) while gold error diff was -0.003. Learning-curve check at m=665: test ask 0.111 (sd 0.000) vs full-cal_age ask 0.111, delta_L -0.768 vs -0.768.

## amazon_digital_music (years, half-life 4.33)

| period | n | error | mean margin | AUROC |
|---|---|---|---|---|
| train (2008-2012) | 12000 | 0.037 | 0.887 | 0.975 |
| cal_fresh (2013) | 6000 | 0.046 | 0.891 | 0.924 |
| cal_age (2015-2018) | 8000 | 0.051 | 0.909 | 0.935 |
| test (2020-2023) | 8000 | 0.068 | 0.888 | 0.921 |

### (a) Diagnosis cal_fresh -> cal_age, judged on test

- Diagnosis: **no_level_shift_detected**, recommendation **monitor**, triggers []. Error 0.046 -> 0.051 (diff +0.005, 95% CI [-0.002, +0.012]); mean margin diff +0.018; AUROC diff +0.012.
- Stale threshold ask on cal_age 0.082 vs budget 0.10; recent delta_L stale -0.581, recalibrated in-sample -0.645, cross-fitted -0.638 (benefit +0.057).
- Reasons: no material level shift or budget-door drift detected on this recent window (error diff +0.005, stale ask rate 0.082 vs budget 0.100); keep auditing -- absence of a detected shift on 8000 labelled recent cases is not proof of no drift
- Schedule **monitor**; sufficient_n **865** (analytic_floor); empirical 400, extrapolated None, analytic floors {'ask_rate_floor': 865, 'expected_errors_floor': 590, 'binding_floor': 865}; recent known-gold 8000, shortfall 0.

| learning curve n_fit | mean |ask-budget| (complement) | p80 | mean delta_L complement | meets criterion |
|---|---|---|---|---|
| 50 | 0.041 | 0.059 | -0.631 | False |
| 100 | 0.025 | 0.038 | -0.658 | False |
| 200 | 0.018 | 0.032 | -0.631 | False |
| 400 | 0.015 | 0.021 | -0.649 | True |
| 800 | 0.014 | 0.020 | -0.656 | True |
| 1600 | 0.007 | 0.011 | -0.653 | True |
| 3200 | 0.007 | 0.011 | -0.655 | True |

- Test (future): stale threshold ask 0.114, delta_L -0.789; recalibrated on cal_age ask 0.139, delta_L -0.869; diff -0.080, bootstrap 95% CI [-0.112, -0.050].
- Learning-curve check at m=865 (sufficient_n 865, reachable True; 20 subsamples of cal_age): test ask 0.140 (sd 0.017, range 0.105-0.173), delta_L -0.873 (sd 0.047); full cal_age threshold test ask 0.139, delta_L -0.869.

### (b) Gated age weighting

- Gate from cal_age window (deployable): **abstain**, failed ['no_within_window_gradient', 'no_measured_benefit']. n_known 8000, gradient oldest-youngest quartile +0.018 (CI [+0.004, +0.032]), decay-weight ratio q25/q75 1.362, matched-ask diff +0.112 (permutation p=0.323, permuted mean +0.121), AUROC diff -0.084 (p=0.090).
- Gate oracle inside test window (diagnostic only): **abstain**, failed ['no_within_window_gradient', 'no_measured_benefit']. n_known 8000, gradient oldest-youngest quartile -0.009 (CI [-0.025, +0.006]), decay-weight ratio q25/q75 1.284, matched-ask diff +0.040 (permutation p=0.502, permuted mean +0.042), AUROC diff -0.071 (p=0.667).

| test arm | AUROC | matched-ask10 delta_L | budget-door ask | budget-door delta_L |
|---|---|---|---|---|
| plain | 0.921 | -0.745 | 0.139 | -0.869 |
| always_weighted | 0.850 | -0.705 | 1.000 | -0.355 |
| gated | 0.921 | -0.745 | 0.139 | -0.869 |

### (c) Period-shift alarm (no gold used)

| comparison | level | KS margin | ask ref -> cur | label-mix TV | gold error diff (evaluation only) |
|---|---|---|---|---|---|
| cal_fresh_to_cal_age | alarm | 0.105 | 0.100 -> 0.082 | 0.005 | +0.005 |
| cal_fresh_to_test | watch | 0.085 | 0.100 -> 0.114 | 0.005 | +0.022 |
| split_half_cal_fresh | no_alarm | 0.014 | 0.100 -> 0.094 | 0.000 | +0.004 |
| split_half_test | no_alarm | 0.024 | 0.100 -> 0.105 | 0.006 | -0.004 |

## arxiv_abstracts (years, half-life 3.5)

| period | n | error | mean margin | AUROC |
|---|---|---|---|---|
| train (2012-2015) | 3870 | 0.040 | 0.584 | 0.906 |
| cal_fresh (2016) | 999 | 0.175 | 0.481 | 0.778 |
| cal_age (2017-2020) | 3212 | 0.201 | 0.448 | 0.810 |
| test (2021-2024) | 3979 | 0.225 | 0.394 | 0.764 |

### (a) Diagnosis cal_fresh -> cal_age, judged on test

- Diagnosis: **no_level_shift_detected**, recommendation **monitor**, triggers []. Error 0.175 -> 0.201 (diff +0.026, 95% CI [-0.003, +0.052]); mean margin diff -0.033; AUROC diff +0.032.
- Stale threshold ask on cal_age 0.112 vs budget 0.10; recent delta_L stale -1.077, recalibrated in-sample -0.952, cross-fitted -0.953 (benefit -0.124).
- Reasons: no material level shift or budget-door drift detected on this recent window (error diff +0.026, stale ask rate 0.112 vs budget 0.100); keep auditing -- absence of a detected shift on 3212 labelled recent cases is not proof of no drift
- Schedule **monitor**; sufficient_n **865** (analytic_floor); empirical 400, extrapolated None, analytic floors {'ask_rate_floor': 865, 'expected_errors_floor': 150, 'binding_floor': 865}; recent known-gold 3212, shortfall 0.

| learning curve n_fit | mean |ask-budget| (complement) | p80 | mean delta_L complement | meets criterion |
|---|---|---|---|---|
| 50 | 0.044 | 0.054 | -1.234 | False |
| 100 | 0.022 | 0.036 | -0.976 | False |
| 200 | 0.021 | 0.031 | -1.065 | False |
| 400 | 0.018 | 0.026 | -0.944 | True |
| 800 | 0.010 | 0.019 | -0.983 | True |
| 1600 | 0.011 | 0.017 | -1.016 | True |

- Test (future): stale threshold ask 0.144, delta_L -1.359; recalibrated on cal_age ask 0.129, delta_L -1.223; diff +0.135, bootstrap 95% CI [+0.086, +0.187].
- Learning-curve check at m=865 (sufficient_n 865, reachable True; 20 subsamples of cal_age): test ask 0.128 (sd 0.009, range 0.120-0.161), delta_L -1.217 (sd 0.062); full cal_age threshold test ask 0.129, delta_L -1.223.

### (b) Gated age weighting

- Gate from cal_age window (deployable): **abstain**, failed ['no_within_window_gradient', 'no_measured_benefit']. n_known 3212, gradient oldest-youngest quartile +0.015 (CI [-0.024, +0.054]), decay-weight ratio q25/q75 1.489, matched-ask diff -0.037 (permutation p=0.259, permuted mean -0.022), AUROC diff -0.012 (p=0.468).
- Gate oracle inside test window (diagnostic only): **abstain**, failed ['no_within_window_gradient', 'no_measured_benefit']. n_known 3979, gradient oldest-youngest quartile +0.001 (CI [-0.036, +0.038]), decay-weight ratio q25/q75 1.478, matched-ask diff +0.020 (permutation p=0.512, permuted mean +0.021), AUROC diff -0.008 (p=0.254).

| test arm | AUROC | matched-ask10 delta_L | budget-door ask | budget-door delta_L |
|---|---|---|---|---|
| plain | 0.764 | -1.006 | 0.129 | -1.223 |
| always_weighted | 0.756 | -0.986 | 0.256 | -1.996 |
| gated | 0.764 | -1.006 | 0.129 | -1.223 |

### (c) Period-shift alarm (no gold used)

| comparison | level | KS margin | ask ref -> cur | label-mix TV | gold error diff (evaluation only) |
|---|---|---|---|---|---|
| cal_fresh_to_cal_age | watch | 0.059 | 0.099 -> 0.112 | 0.039 | +0.026 |
| cal_fresh_to_test | alarm | 0.142 | 0.099 -> 0.144 | 0.021 | +0.050 |
| split_half_cal_fresh | watch | 0.053 | 0.100 -> 0.086 | 0.076 | +0.006 |
| split_half_test | no_alarm | 0.029 | 0.100 -> 0.110 | 0.008 | +0.011 |

## reuters21578 (months, half-life 3.32)

| period | n | error | mean margin | AUROC |
|---|---|---|---|---|
| train (Mar 1987) | 4527 | 0.014 | 0.809 | 0.960 |
| cal_fresh (Apr 1987) | 1641 | 0.051 | 0.739 | 0.948 |
| cal_age (Jun 1987) | 665 | 0.044 | 0.752 | 0.939 |
| test (Oct 1987) | 637 | 0.049 | 0.821 | 0.965 |

### (a) Diagnosis cal_fresh -> cal_age, judged on test

- Diagnosis: **no_level_shift_detected**, recommendation **monitor**, triggers []. Error 0.051 -> 0.044 (diff -0.008, 95% CI [-0.025, +0.013]); mean margin diff +0.014; AUROC diff -0.009.
- Stale threshold ask on cal_age 0.078 vs budget 0.10; recent delta_L stale -0.553, recalibrated in-sample -0.623, cross-fitted -0.623 (benefit +0.069).
- Reasons: no material level shift or budget-door drift detected on this recent window (error diff -0.008, stale ask rate 0.078 vs budget 0.100); keep auditing -- absence of a detected shift on 665 labelled recent cases is not proof of no drift
- Schedule **monitor**; sufficient_n **865** (analytic_floor); empirical None, extrapolated 179, analytic floors {'ask_rate_floor': 865, 'expected_errors_floor': 688, 'binding_floor': 865}; recent known-gold 665, shortfall 200.

| learning curve n_fit | mean |ask-budget| (complement) | p80 | mean delta_L complement | meets criterion |
|---|---|---|---|---|
| 50 | 0.038 | 0.044 | -0.595 | False |
| 100 | 0.029 | 0.041 | -0.586 | False |
| 200 | 0.017 | 0.030 | -0.604 | False |

- Test (future): stale threshold ask 0.083, delta_L -0.670; recalibrated on cal_age ask 0.111, delta_L -0.768; diff -0.097, bootstrap 95% CI [-0.223, +0.000].
- Learning-curve check at m=665 (sufficient_n 865, reachable False; 20 subsamples of cal_age): test ask 0.111 (sd 0.000, range 0.111-0.111), delta_L -0.768 (sd 0.000); full cal_age threshold test ask 0.111, delta_L -0.768.

### (b) Gated age weighting

- Gate from cal_age window (deployable): **abstain**, failed ['no_within_window_gradient', 'no_measured_benefit']. n_known 665, gradient oldest-youngest quartile -0.012 (CI [-0.055, +0.029]), decay-weight ratio q25/q75 1.126, matched-ask diff +0.000 (permutation p=0.975, permuted mean +0.000), AUROC diff +0.002 (p=0.393).
- Gate oracle inside test window (diagnostic only): **abstain**, failed ['insufficient_age_spread', 'no_within_window_gradient', 'no_measured_benefit']. n_known 637, gradient oldest-youngest quartile +0.006 (CI [-0.041, +0.055]), decay-weight ratio q25/q75 1.007, matched-ask diff +0.000 (permutation p=1.000, permuted mean +0.000), AUROC diff +0.000 (p=0.109).

| test arm | AUROC | matched-ask10 delta_L | budget-door ask | budget-door delta_L |
|---|---|---|---|---|
| plain | 0.965 | -0.716 | 0.111 | -0.768 |
| always_weighted | 0.965 | -0.716 | 0.188 | -0.754 |
| gated | 0.965 | -0.716 | 0.111 | -0.768 |

### (c) Period-shift alarm (no gold used)

| comparison | level | KS margin | ask ref -> cur | label-mix TV | gold error diff (evaluation only) |
|---|---|---|---|---|---|
| cal_fresh_to_cal_age | no_alarm | 0.048 | 0.100 -> 0.078 | 0.273 | -0.008 |
| cal_fresh_to_test | alarm | 0.250 | 0.100 -> 0.083 | 0.196 | -0.003 |
| split_half_cal_fresh | watch | 0.050 | 0.100 -> 0.143 | 0.037 | +0.007 |
| split_half_test | watch | 0.059 | 0.097 -> 0.110 | 0.095 | +0.003 |

## Expectations vs outcome (protocol, stated pre-run)

- amazon_digital_music: diagnosis no_level_shift_detected/monitor; schedule monitor, sufficient_n 865 (analytic_floor); gate abstain ['no_within_window_gradient', 'no_measured_benefit']; alarm cal_fresh->test watch, split-half controls no_alarm / no_alarm.
- arxiv_abstracts: diagnosis no_level_shift_detected/monitor; schedule monitor, sufficient_n 865 (analytic_floor); gate abstain ['no_within_window_gradient', 'no_measured_benefit']; alarm cal_fresh->test alarm, split-half controls watch / no_alarm.
- reuters21578: diagnosis no_level_shift_detected/monitor; schedule monitor, sufficient_n 865 (analytic_floor); gate abstain ['no_within_window_gradient', 'no_measured_benefit']; alarm cal_fresh->test alarm, split-half controls watch / watch.

Expectation check, plainly: the protocol expected the diagnosis to fire `recalibrate` on both primaries (Amazon allowed to fail its small shift). It fired on neither -- Amazon's cal_fresh->cal_age error diff was below materiality and arXiv's +0.026 diff had a CI including 0 because cal_fresh n=999 -- so as frozen, the diagnosis is conservative to the point of missing both primaries at the cal_age audit, even though recalibrating then would have helped Amazon on test and hurt arXiv. The gate abstained everywhere, as expected, avoiding the always-weighted harm. The alarm alarmed on arXiv and Reuters (error flat on Reuters) and only watched on Amazon (error up); split-half controls never alarmed but watched in 3 of 6 cases, so the watch level is sensitive, especially where date-ordered halves are not iid (Reuters).

## Reading this honestly

- Diagnosis negative, not spun: `monitor` on both primaries means the frozen materiality+CI rule did not schedule the recalibration that, in hindsight, helped Amazon on test (-0.080 delta_L) -- and also did not schedule the one that hurt arXiv (+0.135). Cross-fitted in-window benefit pointed the right way on both (+0.057 Amazon, -0.124 arXiv) but was frozen as reported-not-a-trigger for the budget reason in the protocol; promoting it now would be tuning on the validation outcome, so it is recorded as a candidate for a future frozen protocol, not adopted.
- The gate's apply path is exercised only by synthetic unit tests (tests/test_staleness_revival.py) unless a dataset above opened it; abstaining everywhere on real data shows harm avoided, not benefit captured.
- Diagnosis and learning curve are in-window (cal_fresh -> cal_age); test is a further period, so recalibration restoring the cal_age level need not restore the test level, and delta_L at cost 20 can reward asking over budget where error is high. Ask-rate restoration and delta_L are both reported; neither alone is the verdict.
- The alarm uses no gold: a miss where error rose with flat margins, or a fire where error was flat, is the expected failure mode of an unlabelled distribution alarm, stated in its caveats, not a surprise to explain away.
- Reuters test ages span days (prior report), so its gate/alarm numbers price a short-horizon secondary split, not pooled evidence with the primaries.
- Bootstrap CIs hold thresholds fixed and resample test cases only; calibration/classifier uncertainty is excluded, as in the prior run.
