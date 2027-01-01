# Score-free mode: when the system exposes no scores

Some systems return one label and nothing else: a vendor API, a
robot planner that emits one action, a model behind a wall where
logits are not loggable. There is no margin to gate on. What
exists is stability: call the system several times on the same
case and count how often it gives the same answer.

## The signal

`agreement_signal(samples)` summarises repeated labels for one
case: plurality label, runner-up, agreement rate (share equal
to the plurality), margin (top share minus runner-up share).
`from_agreement(samples_per_case, gold=...)` turns vote counts
into ordinary gate cases — vote shares as probabilities — so
fit/evaluate, the three doors, triage and reports all work
unchanged with `Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)`.

Two choices of commit candidate:

- `candidate="plurality"` (default): the majority label commits.
  Natural when resampling *is* the decision procedure
  (self-consistency voting).
- `candidate="first"`: the first sample — the answer the
  pipeline already produced — commits, and the signal is the
  share of resamples agreeing with it. Gate with
  `Gate(score_type="scores", signal="margin", cost_ratio=20, answer_reliability=1.0)`. Use this when
  resamples only check an existing answer (paraphrase or
  perturbation checks): plurality can flip the commit to a
  label the system never chose and inflate the error rate.

## The wrapper

```python
from commit_or_ask import Gate, evaluate
from commit_or_ask_labs import BlackBoxSampler

sampler = BlackBoxSampler(
    predict,                 # x -> one label, no scores
    n_samples=5,
    perturb=paraphrase,      # optional: (x, rng, i) -> variant
    seed=0,
    call_cost_in_asks=0.1,   # one extra call = 0.1 asks
)
cal, _ = sampler.sample_many(cal_inputs, gold=cal_gold_labels)
gate = Gate(score_type="probabilities", cost_ratio=20, answer_reliability=1.0)
gate.fit(cal.cases, cal.gold, ask_budget=0.10)
decision, sampled = sampler.decide(x, gate)
```

Without `perturb`, repeated calls rely on the system's own
stochasticity (sampling temperature). With it, calls 2..n see
paraphrased/perturbed inputs and call 1 sees the original.
Identical inputs are cached (no new calls); clear the cache
when the underlying system changes, because a cached case
reuses its old agreement.

## Cost: resampling is not free

Every case pays `n_samples - 1` extra calls, committed or not.
`call_cost_in_asks` prices one extra call in the gate's loss
unit (one ask). `net_delta_l(delta_L, n_samples,
call_cost_in_asks)` subtracts the resampling bill from a gross
delta_L; `sampler.cost_summary()` totals it. At n=5 and a call
costing a tenth of an ask, resampling costs 0.4 asks per case —
enough to eat a large share of a typical budget-door saving.
Omitting `call_cost_in_asks` raises (no silent prices); pass `0`
explicitly to declare gross-only, or illustrative mode labelled. At call
cost equal to an ask, score-free gating almost never pays. Cheap calls or expensive wrong commits are the regime
where it works.

## When it helps, when it cannot

Helps when: something genuinely varies between calls
(temperature, paraphrase, perturbation), calls are cheap
relative to a wrong commit, and calibration labels exist to
fit the threshold — vote share is stability, not a calibrated
probability, and 4/5 agreement does not mean 80% correct.

Cannot help when:

- **The system is deterministic and inputs are identical.**
  Agreement is 1.0 everywhere and carries no signal;
  `from_agreement`/`sample_many` warn when every case is
  unanimous. Vary something, or there is nothing to price.
- **Perturbations are too weak or too strong.** Too weak:
  unanimous, no signal. Too strong: disagreement measures the
  perturbation, not the case. Perturbation strength sets the
  signal and must be calibrated like any other choice — see
  [perturbation.md](perturbation.md): a seeded text-perturbation
  strength ladder plus `calibrate_perturbation()`, which
  recommends the weakest usable strength or reports an honest
  no-signal floor.
- **Resolution matters.** Vote share takes n+1 values. Ties
  are common, budget doors undershoot (achieved ask rate is
  the number to read), and n=5 ranks errors measurably worse
  than n=10 in validation. More samples cost more calls;
  that trade-off is the design knob.
- **The sampling scale is wrong.** In simulation, resampling
  from a near-uniform distribution (raw softmax of small
  similarity scores) gave AUROC ~0.51 — no signal — while
  temperature-calibrated sampling recovered most of the
  score-based ranking. A black box sampled at the wrong
  temperature is the same trap.

## Measured degradation (2026-12-22)

Scores hidden on four real sources, labels resampled from
temperature-calibrated softmax, means over 5 replicates
(`experiments/scorefree-2026-12-22/`, protocol frozen pre-run):

| source | score AUROC | agreement n=5 | agreement n=10 | budget dL scores | budget dL n=10 |
|---|---|---|---|---|---|
| BANKING77 | 0.879 | 0.841 | 0.861 | -1.44 | -1.58 |
| AG News | 0.791 | 0.771 | 0.791 | -0.69 | -0.89 |
| FEVER | 0.637 | 0.603 | 0.614 | -0.71 | -0.47 |
| HotpotQA hop-2 | 0.677 | 0.682 | 0.688 | -1.39 | 0.00 |

Read honestly: AUROC mostly survives at n=10, but budget-door
delta_L degrades more than AUROC suggests — coarse vote-share
ties undershoot the ask budget (HotpotQA achieved 0 asks at a
10% budget), and plurality error rates run above argmax error
rates. `candidate="first"` preserves the original error rate
and recovers part of the budget saving (BANKING77 -1.18,
FEVER raw -0.68) at somewhat lower AUROC. Cost-ratio-20 doors
degenerated to always-ask in most cells; the budget door is
the deployable comparison. This simulates stochastic
resampling, not paraphrase agreement on a live system — that
transfer is unproven.

## Weak output-only signals

`text_signals(text)` / `rank_by_text_uncertainty(texts)` rank
answers by hedging markers and length. Labelled weak because
they are: measured AUROC vs model error was 0.50 (BANKING77),
0.53 (AG News) — near chance. Use only to order a review queue
when neither scores nor resampling exist, and validate against
labels before trusting the order. Never a threshold basis
without that validation.

Agreement-as-signal stands on self-consistency sampling (Wang
et al., "Self-Consistency Improves Chain of Thought Reasoning in
Language Models," ICLR 2023): majority vote over sampled paths.
This door gates on the vote share instead of only voting with
it. See `citation.md`.
