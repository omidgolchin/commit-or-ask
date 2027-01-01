"""Materials screening VoI (synthetic, labelled)."""
from commit_or_ask_labs import (
    ScreenCandidate, compare_ask_vs_test, select_batch,
)

candidates = [
    ScreenCandidate(mean=72, sd=9, label="alloy-114", cost=1.0),
    ScreenCandidate(mean=81, sd=4, label="alloy-207", cost=1.0),
    ScreenCandidate(mean=60, sd=15, label="alloy-331", cost=1.0),
    ScreenCandidate(mean=77, sd=2, label="alloy-402", cost=1.0),
]
print(compare_ask_vs_test(candidates[0], tau=77, test_sd=2,
                          expert_reliability=0.9, test_cost_payoff=0.0, expert_cost_payoff=0.0))
batch = select_batch(candidates, tau=77, budget=2, test_sd=2,
                     cost_in_payoff=0.05)
print("test:", [candidates[i].label for i in batch["selected"]])
