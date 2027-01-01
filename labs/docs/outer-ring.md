# The outer ring: before and after the decision

The core gate decides *act or ask, at what price, proven how*.
Five moments around that decision used to be improvised by the
caller. The outer ring (`outer.py`) prices each of them on the
same spine: `Case` in, `Decision` out, no silent prices.

## 1. Live monitor — after deployment

Scores drift: new users, new sensors, model updated. A threshold
learned last month quietly becomes wrong.

```python
from commit_or_ask_labs import LiveMonitor

monitor = LiveMonitor(calibration_cases, threshold=0.8)
report = monitor.observe(new_batch)   # gold where known (audit slice)
report["status"]   # ok / watch / alarm / recalibrate / insufficient_data
```

Signals: ask-rate shift, committed-band error shift (labelled
committed cases only), confidence-distribution KS vs the
calibration baseline, and a one-sided CUSUM on committed errors.
Below `min_batch` the status is `insufficient_data`, never
"healthy". `monitor.recalibrate(recent_cases, error_cost=...,
ask_cost=..., answer_reliability=...)` refits the threshold by
the priced sweep, or abstains: `collect_labels` with the count
still needed, or `score_not_discriminating` when confidence no
longer separates right from wrong on recent data.

## 2. Ask design — what exactly to ask

"Which object?" with five options costs more than "the red one?"
`design_ask` prices question shapes — `confirm_top` (yes/no),
`choose_top2`, `choose_topk`, `choose_all` — each with its own
declared cost and answerer reliability. A question partitions
the candidates; the answerer names the correct partition with
the declared reliability, else a uniform wrong one, and the best
candidate in the named partition is committed. Expected loss is
exact over the posterior, and committing without asking competes
on the same scale.

```python
from commit_or_ask import design_ask

out = design_ask(case, error_cost=20,
                 question_costs={"confirm_top": 0.5, ...},
                 reliabilities={"confirm_top": 0.98, ...})
out["decision"].question   # "wrench?" or "wrench or hammer?"
```

## 3. Expert model — who to ask

An "expert" is anyone or anything that can resolve a case: a
human operator, a senior reviewer, a bigger model, a lab test.
Each carries declared reliability (overall, or per group when
strength varies), price per ask, latency, and capacity.

```python
from commit_or_ask_labs import Expert, route_to_expert, assign_experts

experts = [Expert("operator", reliability=0.90, price=1, kind="human"),
           Expert("big-model", reliability=0.99, price=3, kind="model",
                  latency_minutes=2)]
route_to_expert(case, experts, error_cost=20,
                latency_price_per_minute=0.1)
assign_experts(cases, experts, error_cost=20,
               latency_price_per_minute=0.1)  # capacity-aware, greedy
```

Routing minimises price + priced latency + residual error, and
"commit, ask nobody" can win. `estimate_expert_reliability`
fits reliability from resolved-case history with Wilson
intervals, so declared guesses can be replaced by measurements.
Missing per-group reliability raises — no silent reliability.

## 4. Congestion price — asking costs more when the queue is full

A fixed ask price assumes infinite reviewer patience.
`congestion_price(base, utilisation, slope=..., power=...)`
rises with queue utilisation; `congestion_priced_queue` admits
rows by expected loss avoided per minute while capacity lasts
and net gain exceeds the congestion price, and reports the
shadow price of capacity by finite difference (net gain of one
more reviewer-minute under the same greedy admission; zero when
capacity does not bind). Admission is greedy by gain/minute, a
knapsack approximation, labelled in the output.

## 5. Act now, correct later

Sometimes acting wrong is cheap to undo: a draft, a reversible
move, a provisional label. `correct_later_decision` prices the
third option beside commit and ask: flag cost always, correction
cost when wrong, correction success probability, residual harm
when correction fails. `evaluate_correct_later` measures the
priced policy against always-commit and always-ask on labelled
cases with bootstrap intervals.

## Honesty rules

Every cost, reliability, latency price and congestion slope is
declared, or `illustrative_prices=True` fills labelled defaults
recorded in `prices_assumed` on every output. Expected losses
are exact only under the stated models: posterior = normalised
scores (uncalibrated scores, uncalibrated posterior); expert
reliability independent of case difficulty unless declared per
group; greedy assignment is not a proven optimum. See
`OUTER_CAVEAT` and `docs/reliability.md`.
