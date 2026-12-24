"""Independent check of Arm D headline numbers from saved artefacts.

Recomputes MuSiQue primary contrasts from per_episode_primary_d.json
(point estimates only; bootstrap CIs are seed-fixed in run_d_musique.py)
and re-evaluates the PROTOCOL_D adoption gates from the two results
JSONs. Prints PASS/FAIL per check; exits nonzero on any mismatch.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def main():
    mus = load("results_d_musique.json")
    sim = load("results_d_sim.json")
    per = load("per_episode_primary_d.json")
    prim = mus["cells"]["V1_standard_budget_0.15"]
    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label, detail)
        ok = ok and cond

    for a, b in (("adj_cum", "err_only"), ("adj_cum_se", "err_only"),
                 ("adj_cum", "current"), ("adj_cum_se", "current"),
                 ("adj_cum_se", "adj_cum"), ("current", "err_only")):
        d = [x - y for x, y in zip(per["loss"][a], per["loss"][b])]
        got = sum(d) / len(d)
        ref = prim["contrasts"]["%s_minus_%s" % (a, b)]["delta"]
        check("musique primary %s-%s" % (a, b), abs(got - ref) < 1e-12,
              "recomputed %+.6f saved %+.6f" % (got, ref))
    check("replication vs Arm A",
          prim["replication_check_current_minus_err_only"]["abs_diff"]
          < 1e-9)
    check("hashes match Arm A", mus["data"]["hashes_match_results_a"])

    def md(cell, key):
        return mus["cells"][cell]["contrasts"][key]["delta"]

    def sd(cell, key):
        return sim["cells"][cell]["contrasts"][key]["delta"]

    gates = {}
    for x in ("adj_cum", "adj_cum_se"):
        g = {}
        g["D1"] = md("V1_standard_budget_0.15", x + "_minus_current") \
            <= 0.02 and all(
                abs(prim["contrasts"][x + "_minus_" + ref]
                    ["ask_rate_diff"]) <= 0.005
                for ref in ("err_only", "current"))
        g["D2"] = all(md(c, x + "_minus_current") <= 0.05 for c in
                      ("V1_standard_budget_0.1", "V1_standard_budget_0.25",
                       "V2_chain_only_budget_0.15"))
        g["D3"] = all(
            sd(c, x + "_minus_err_only")
            <= 0.8 * sd(c, "adj_cum_minus_err_only")
            and sd(c, x + "_minus_current") < 0
            for c in ("A_c1", "A_c2"))
        g["D4"] = sd("B_sigma1.5", x + "_minus_err_only") <= 0.04 and \
            sim["pooled_batches"]["B_sigma1.5"][x][
                "pooled_equal_weight"] <= 0.025
        g["D5"] = abs(sd("A_c0", x + "_minus_err_only")) <= 0.02
        g["D6"] = sd("C_mixed_c1_sigma1", x + "_minus_current") <= 0.03
        g["default_gate"] = all(g.values())
        g["opt_in"] = (not g["default_gate"]
                       and all(g[k] for k in ("D3", "D4", "D5", "D6"))
                       and md("V1_standard_budget_0.15",
                              x + "_minus_err_only") <= 0.10)
        gates[x] = g
        print(x, g)
    f = {}
    c1 = sim["cells"]["A_c1"]["contrasts"]["adj_cum_se_minus_adj_cum"]
    f["F1"] = c1["delta"] <= 0.03 and c1["ci"][1] <= 0.06
    f["F2"] = sim["pooled_batches"]["D_small_c0"]["adj_cum_se"][
        "pooled_equal_weight"] < sim["pooled_batches"]["D_small_c0"][
        "adj_cum"]["pooled_equal_weight"] and \
        sd("D_small_c0", "adj_cum_se_minus_err_only") <= 0.02
    f["F3"] = md("V1_standard_budget_0.15", "adj_cum_se_minus_current") \
        <= md("V1_standard_budget_0.15", "adj_cum_minus_current") + 0.02
    print("form choice F:", f, "choose adj_cum_se iff all:", all(f.values()))
    print("ALL CHECKS PASS" if ok else "MISMATCHES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
