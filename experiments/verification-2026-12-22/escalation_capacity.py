"""EscalationGate evidence: dominated tier + capacity redesign.

Synthetic (labelled): same generator as bench_scale.make_cases.
Questions:
1. Uncapped, is one tier always rate 0 across prices/reliabilities?
2. With a binding ask capacity, does the three-action gate beat
   every capacity-respecting two-action alternative on held-out
   data (ask-only capped, escalate-only, always-commit)?
   The uncapped ask-only gate is shown as a reference that
   violates the capacity, not as a competitor.
"""

import json
import math
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from bench_scale import make_cases          # noqa: E402
from commit_or_ask import EscalationGate    # noqa: E402

warnings.simplefilter("ignore")


def fit_eval(cal, cal_gold, test, test_gold, **kw):
    kw.setdefault("cost_ratio", 20.0)
    gate = EscalationGate(**kw).fit(cal, cal_gold)
    result = gate.evaluate(test, test_gold)
    return gate, result


def dominated_sweep():
    cal, cal_gold, _ = make_cases(3000, seed=101)
    checked = zero = 0
    for ask_price in (0.5, 1.0, 3.0, 8.0):
        for esc_price in (0.5, 1.0, 3.0, 8.0):
            for ask_rel in (1.0, 0.9, 0.7):
                for esc_rel in (1.0, 0.99, 0.8):
                    gate = EscalationGate(
                        cost_ratio=20.0, ask_price=ask_price,
                        escalate_price=esc_price,
                        answer_reliability=ask_rel,
                        escalate_reliability=esc_rel).fit(
                            cal, cal_gold)
                    checked += 1
                    if gate.fit_rates[gate.dominated_tier] == 0.0:
                        zero += 1
    return {"configs": checked, "dominated_rate_zero": zero}


def scenario(name, seeds=8, n=8000, cap_tier="ask", **base):
    cap = base.pop("ask_capacity")
    capped = {cap_tier + "_capacity": cap}
    policies = {
        "always_commit": dict(ask_capacity=0.0,
                              escalate_capacity=0.0),
        "ask_only_capped": dict(ask_capacity=cap,
                                escalate_capacity=0.0),
        "escalate_only": dict(ask_capacity=0.0),
        "three_action": capped,
        "ask_only_uncapped_ref": dict(),
    }
    if cap_tier == "escalate":
        # Capacity-respecting two-action rival is escalate-only
        # capped; ask-only capped would break the escalate cap
        # story, so replace it.
        policies["ask_only_capped"] = dict(
            ask_capacity=0.0, escalate_capacity=cap)
    losses = {p: [] for p in policies}
    rates = {p: [] for p in policies}
    for seed in range(seeds):
        cal, cal_gold, _ = make_cases(n, seed=1000 + seed)
        test, test_gold, _ = make_cases(n, seed=2000 + seed)
        for policy, kw in policies.items():
            gate, result = fit_eval(cal, cal_gold, test, test_gold,
                                    **{**base, **kw})
            losses[policy].append(result["gate_loss"])
            rates[policy].append((result["ask_rate"],
                                  result["escalate_rate"]))
    out = {"scenario": name, "ask_capacity": cap, **base,
           "seeds": seeds, "n_cal_test": n, "policies": {}}
    for policy in policies:
        vals = losses[policy]
        out["policies"][policy] = {
            "loss_mean": round(sum(vals) / len(vals), 4),
            "ask_rate_mean": round(
                sum(r[0] for r in rates[policy]) / seeds, 4),
            "escalate_rate_mean": round(
                sum(r[1] for r in rates[policy]) / seeds, 4),
        }
    # Paired diff vs best capacity-respecting two-action policy,
    # best chosen per seed (conservative for three_action).
    # Capacity-respecting rivals only: with an escalate cap,
    # uncapped escalate_only breaks the cap and is no rival.
    rivals = ("always_commit", "ask_only_capped") \
        if cap_tier == "escalate" else \
        ("always_commit", "ask_only_capped", "escalate_only")
    diffs = []
    for i in range(seeds):
        best_two = min(losses[p][i] for p in rivals)
        diffs.append(losses["three_action"][i] - best_two)
    mean = sum(diffs) / seeds
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs)
                   / (seeds - 1))
    out["three_minus_best_two_action"] = {
        "mean": round(mean, 4),
        "se": round(sd / math.sqrt(seeds), 4),
        "per_seed": [round(d, 4) for d in diffs],
    }
    return out


if __name__ == "__main__":
    print(json.dumps({"dominated_sweep": dominated_sweep()}))
    for name, kw in [
            ("cap10_esc5", dict(ask_capacity=0.10,
                                escalate_price=5.0)),
            ("cap05_esc5", dict(ask_capacity=0.05,
                                escalate_price=5.0)),
            ("cap20_esc3", dict(ask_capacity=0.20,
                                escalate_price=3.0)),
            ("cap10_esc10", dict(ask_capacity=0.10,
                                 escalate_price=10.0)),
            ("cap10_reliability", dict(
                ask_capacity=0.10, escalate_price=5.0,
                answer_reliability=0.9,
                escalate_reliability=0.99)),
            ("cap10_on_expensive_tier_no_rescue", dict(
                ask_capacity=0.10, ask_price=5.0,
                escalate_price=1.0)),
    ]:
        print(json.dumps(scenario(name, **kw)))
    print(json.dumps(scenario(
        "esc_cap10_esc_cheap_symmetric", cap_tier="escalate",
        ask_capacity=0.10, ask_price=5.0, escalate_price=1.0)))
