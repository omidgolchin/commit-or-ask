"""Recompute Arm A primary contrast from saved per-episode losses."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
per = json.load(open(os.path.join(HERE, "per_episode_primary.json")))
res = json.load(open(os.path.join(HERE, "results_a.json")))
ev = res["variants"]["V1_standard"]["budgets"]["0.15"]
for name, losses in per.items():
    got = sum(losses) / len(losses)
    want = ev["arms"][name]["loss_per_episode"]
    assert abs(got - want) < 1e-9, (name, got, want)
d = [a - b for a, b in zip(per["err_damage"], per["err_only"])]
delta = sum(d) / len(d)
want = ev["contrasts"]["err_damage_minus_err_only"]["delta"]
assert abs(delta - want) < 1e-9, (delta, want)
print(f"OK n={len(d)} primary delta={delta:+.6f} matches results_a.json")
