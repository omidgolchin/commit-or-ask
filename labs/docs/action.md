# Action commits: robotics and manufacturing

Your system ranks candidate actions — grasp this object, pass this
part, shut this line down — and commits. Wrong commits have
physical, asymmetric costs; asking an operator takes time the
process may not have; and some actions must never be priced at
all. `ActionGate` prices the menu explicitly: **commit / ask /
stop / escalate**, under hard safety and latency constraints.

```python
from commit_or_ask_labs import ActionCase, ActionGate

gate = ActionGate(safety_min_top1=0.99)  # from YOUR safety case
case = ActionCase(
    scores=[0.6, 0.4], labels=["grasp A", "grasp B"],
    tier="irreversible",          # reversible|costly|irreversible|safety_critical
    wrong_costs=[0, 50],          # cost if true candidate is B
    ask_cost=1, stop_cost=3,      # operator question / safe halt
    ask_latency_s=20, deadline_s=60, delay_cost_per_s=0.01,
    operator_reliability=1.0)
decision = gate.decide(case)      # action, expected_losses, reason
```

## Why this is a real workflow

Uncertainty-triggered human assistance is a named pattern in
robotics: Kaipa et al. (NIST, IEEE CASE 2016) evaluate part
recognition/pose confidence to decide "whether to proceed with
the task execution or to request assistance from a human" in
unstructured bin-picking. RoboSAM ("human-on-call", University of
Maryland) estimates task success probability before beginning and
calls a remote human when unsure, noting intervention before the
problem is far cheaper than recovering from a shutdown, and a
failed grasp can jam material handling and shut down the line.
Collaborative bin-picking cells ask the operator to separate
entangled objects and signal via HMI. Alarm management gives a
capacity anchor, with qualifiers that matter: EEMUA Publication
191 / ANSI/ISA-18.2 benchmark **annunciated alarms** in steady
operation at roughly **6 per hour per operating position as
"very likely acceptable"** (about 1 per 10 minutes) and roughly
**12 per hour as the maximum manageable** average. Three
qualifiers before borrowing the number: (1) alarms are not asks —
an alarm announces an abnormal condition needing response; a
gate's ask is a question the system chooses to pose, usually
cheaper to answer and schedulable, so the alarm benchmark is an
order-of-magnitude anchor for operator attention, not a limit
on asks; (2) the benchmark is a long-term average rate in
steady operation, with separate flood criteria for upsets — it
says nothing about bursts; (3) `decide_many(ask_capacity=...)`
rations asks **per batch with no time window** — capacity 6
means 6 asks in that batch, whether the batch spans a minute or
a shift. Converting an hourly anchor into a batch capacity is
your arithmetic: capacity ≈ rate × batch duration in hours,
per operator. Ask *rate* is a capacity, not only a price, which
is why the rationing exists.

## The three declared inputs

1. **Asymmetric costs.** `wrong_costs` per true candidate (or a
   choice-by-truth `cost_matrix`): scrapping a good part and
   passing a defective one are different numbers. Cited anchors,
   never defaults: Scania APS owner-set costs 10 (false alarm) vs
   500 (missed failure); cost-of-quality rule of thumb 1:10:100
   for defects caught at station / downstream / in field (rule of
   thumb, labelled); Siemens downtime survey $36k–$2.3M per lost
   hour in large plants (vendor survey, upper anchor).
2. **Tiers are vetoes, not prices.** `safety_critical` is never
   auto-committed unless you declare `safety_min_top1` from your
   own safety case and it is met; with no declared floor it always
   routes to ask/escalate/stop. This mirrors how safety standards
   treat stop categories and reduced-speed teach mode as hard,
   non-priced constraints. This library is not safety-rated and
   certifies nothing.
3. **Latency.** `ask_latency_s` vs `deadline_s`: a door slower
   than the deadline is infeasible; `delay_cost_per_s` prices the
   wait. When asking is infeasible and committing is blocked,
   stop is the remaining door.

Operator reliability below 1 leaves residual expected loss
`(1-r) x expected commit loss`, labelled an approximation.

## Calibration is a prerequisite, enforced

Expected-loss arithmetic prices probabilities as if they mean
what they say. Saturated probabilities that are mostly wrong
look safe to commit — measured on SECOM below, that failure
made the gate buy nothing. So the gate diagnoses before it
trusts:

```python
gate = ActionGate(calibration="require")   # or "warn" (default) / "off"
report = gate.check_calibration(labelled_cases)  # ECE, accuracy vs
        # mean top1, saturation share, Brier, NLL, verdict
fit = gate.fit_calibration(calibration_cases)    # temperature, applied
        # thereafter; verify on held-out cases, fit is in-sample
decision.calibration_blocked   # require mode refused the commit
decision.calibration_warning   # warn mode: attached, still priced
```

`check_calibration` verdicts: `ok`, `miscalibrated` (top-label
ECE or |mean top1 − accuracy| above declared `max_ece=0.05`),
`insufficient_data` (below `min_calibration_n=30` labelled
cases; never a pass). The 0.05 default is a heuristic anchor,
not a standard: Guo, Pleiss, Sun & Weinberger (2017) report ECE
(with **15 bins**) "typically between 4 to 10%" for miscalibrated
modern nets — e.g. ECE 0.046 for a CIFAR-10 ResNet-110 before
calibration — so 0.05 sits inside the range they call
miscalibrated, and a pass at ECE 0.049 is not "well calibrated"
in any absolute sense. Bin count also moves ECE: this library
defaults to `n_bins=10`, Guo et al. use 15, so ECE values are
not directly comparable across the two; state bins when you
report ECE. And the ECE here is **top-label** ECE: it bins only
the winning candidate's confidence against whether the winner
was right. It says nothing about the rest of the probability
vector — a model can have perfect top-label ECE and badly wrong
runner-up probabilities, which is exactly what margin signals
and `wrong_costs` arithmetic consume. Brier and NLL in the
report do score the full vector; read them alongside ECE.
`calibration="require"` blocks commit until a check passes; the
case then routes to ask/escalate/stop under the same
latency/safety rules. `fit_calibration` fits one temperature by
NLL (temperature scaling, Guo et al. 2017) and applies it
thereafter; its `report_after` is **in-sample** — the same cases
fitted the temperature and judged it — so verify with
`check_calibration` on held-out cases before `require` mode
trusts it. Input types: `fit_temperature(cases, gold)` treats
each case's scores as **logits** (divided by T, then softmax);
pass log-probabilities if you hold probabilities, not the
probabilities themselves. For a single binary score, Platt
scaling (`referral.fit_platt`) is logistic regression on
`logit(p)` and adds an intercept temperature cannot express;
isotonic needs roughly 1000+ calibration cases (scikit-learn
calibration guidance).
Naive Bayes is the canonical saturator: unrealistic independence
assumptions push probabilities toward 0 and 1
(Niculescu-Mizil & Caruana 2005) — exactly the SECOM pattern.
Calibration cannot manufacture signal: a calibrated
signal-free model makes the gate ask almost everything, which
is honest and unusable; fix the model.

Sources: Guo, Pleiss, Sun & Weinberger (2017),
http://proceedings.mlr.press/v70/guo17a/guo17a.pdf ;
Niculescu-Mizil & Caruana (2005),
https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf ;
scikit-learn CalibratedClassifierCV,
https://scikit-learn.org/dev/modules/generated/sklearn.calibration.CalibratedClassifierCV.html ;
Kaipa et al. (2016) bin-picking human intervention,
https://www.nist.gov/publications/enhancing-robotic-unstructured-bin-picking-performance-enabling-remote-human

## Evaluation

`evaluate_action(cases, gate)` on gold-labelled logs: gate vs
always-commit (bootstrap CI), always-ask, random matched
intervention; action rates, wrong commits per 100, per-tier
breakdown, safety blocks, ask-infeasible count.
`from_action_logs(rows)` adapts dict logs.

## Measured (2026-12-23, `experiments/discipline-expansion-2026-12-23/`)

Protocol frozen pre-run. No public dataset joins scores, costs,
latency and outcome, so costs/latency are a declared synthetic
overlay on real labels — mechanics and cost sensitivity, not
field efficacy.

- **AI4I 2020 predictive maintenance (synthetic dataset, labelled):**
  gate loss 0.445 vs always-commit 1.348, delta -0.903
  [-1.112, -0.713]; wrong commits 3.92 -> 1.18 per 100 at 26.9%
  ask rate. Capacity arm rationed 1,344 uncapped asks to 250.
- **SECOM (real semiconductor line): negative.** Naive Bayes
  probabilities saturated and mostly wrong (73.6% wrong commits
  always-commit); gate asked only 1.7%, delta -0.009
  [-0.045, +0.018]. The gate inherits calibration: confident
  wrong scores look safe to commit. Temperature-calibrated
  addendum arm: gate asked 99.5% — it correctly refused to
  commit a signal-free model, which is inspection of everything,
  not a usable gate. Calibrate first (`fit_temperature`,
  `check_scores`); a gate cannot manufacture signal.
- **Latency/safety arm (both datasets):** safety-critical with
  ask latency past deadline routed 100% to stop, 0 wrong commits.
  Behavioural guarantee, unit-tested, not an empirical claim.

## Measured: calibration prerequisite (2026-12-23, `experiments/model-domains-2026-12-23/action/`)

Protocol frozen pre-run; Gaussian NB, stratified
train/calibration/test 50/25/25, declared synthetic cost
overlay as before. Arms: raw (warn), raw + `calibration=
"require"`, temperature fitted on calibration only.

| Dataset | Cal check | Raw gate | Require | Temperature |
|---|---|---|---|---|
| SECOM (real) | miscalibrated: ECE 0.734, acc 26% vs top1 0.996, 96.7% saturated | loss 8.53, ask 2.8%, wrong 66.7/100 | 0 commits, ask 100%, loss 1.00 | T=3884, test ECE 0.674→0.189 (still miscalibrated), ask 100% |
| AI4I (synthetic) | ok: ECE 0.024 | loss 0.482, ask 22.1% | identical to raw | test ECE 0.018→0.009 but ask 62.7%, loss 0.685 — **temperature hurt gate loss** |
| Steel Plates Faults (real, 7-class) | miscalibrated: ECE 0.327, acc 62% vs top1 0.949 | loss 11.68, wrong 26.9/100 | 0 commits, ask 100% | T=18.6, test ECE 0.358→0.107 (still miscalibrated), ask 93.1%, loss 1.01 |
| Robot Execution Failures LP1 (real, n=88) | insufficient_data (cal n=21) | loss 0, commit 100%, test acc 100% | 0 commits, loss 1.00 — **require cost real loss here** | ask 58.3%, loss 0.583, test ECE 0→0.099 |

Reading, negatives included: the diagnostic flags SECOM/Steel
before committing; require mode never commits on a failed or
absent check (behavioural, unit-tested). But refusal means
asking everything — safe, not a usable inspection policy — and
on Robot LP1 the model was actually right and require mode
paid for unverifiability. Temperature lowered held-out ECE on
3 of 4 datasets yet never produced a usable gate where the raw
model was broken, and on AI4I it traded a better ECE for a
worse loss at the declared ask price. Calibration is a
prerequisite for trusting the arithmetic, not a repair for a
weak model. Steel Plates Faults: UCI 198, DOI
10.24432/C5J88N. Robot Execution Failures: UCI 138,
https://archive.ics.uci.edu/dataset/138/robot+execution+failures
(post-detection force/torque; routing a detected failure, not
prevention).
