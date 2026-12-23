"""ActionGate calibration + referral floor validation.

Protocol: PROTOCOL.md (frozen 2026-12-23 before run). Data in
data/ (steel/robot) and reused SECOM/AI4I zips from the
discipline-expansion experiment; not redistributed. Gaussian NB
(hand-rolled), stratified train/calibration/test 50/25/25.
Costs are a declared synthetic overlay (see protocol).
"""
import csv
import io
import json
import math
import random
import sys
import warnings
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from commit_or_ask.action import ActionCase, ActionGate, evaluate_action
from commit_or_ask.referral import ScreeningGate, apply_platt, fit_platt

DATA = HERE / "data"
PRIOR = HERE.parents[1] / "discipline-expansion-2026-12-23" / "data"


# ---------- Gaussian NB ----------
def fit_nb(X, y):
    classes = sorted(set(y))
    stats = {}
    for c in classes:
        rows = [x for x, t in zip(X, y) if t == c]
        mus, vars_ = [], []
        for j in range(len(X[0])):
            col = [r[j] for r in rows if r[j] is not None]
            mu = sum(col) / len(col) if col else 0.0
            var = sum((v - mu) ** 2 for v in col) / len(col) if col else 1.0
            mus.append(mu)
            vars_.append(max(var, 1e-6))
        stats[c] = (len(rows) / len(y), mus, vars_)
    return classes, stats


def nb_probs(model, x):
    classes, stats = model
    logps = []
    for c in classes:
        prior, mus, vars_ = stats[c]
        lp = math.log(prior)
        for j, v in enumerate(x):
            if v is None:
                continue
            lp += -0.5 * (math.log(2 * math.pi * vars_[j])
                          + (v - mus[j]) ** 2 / vars_[j])
        logps.append(lp)
    top = max(logps)
    w = [math.exp(v - top) for v in logps]
    s = sum(w)
    return [v / s for v in w]


def stratified_split(X, y, seed=0):
    """50/25/25 train/calibration/test, stratified by class."""
    rng = random.Random(seed)
    parts = [[], [], []]
    for c in sorted(set(y)):
        idx = [i for i, t in enumerate(y) if t == c]
        rng.shuffle(idx)
        n = len(idx)
        parts[0] += idx[:n // 2]
        parts[1] += idx[n // 2:n // 2 + n // 4]
        parts[2] += idx[n // 2 + n // 4:]
    out = []
    for part in parts:
        rng.shuffle(part)
        out.append(([X[i] for i in part], [y[i] for i in part]))
    return out  # (train, cal, test)


# ---------- datasets ----------
def load_secom():
    with zipfile.ZipFile(PRIOR / "secom.zip") as z:
        data = z.read("secom.data").decode().strip().splitlines()
        labels = z.read("secom_labels.data").decode().strip().splitlines()
    X = [[None if v == "NaN" else float(v) for v in line.split()]
         for line in data]
    y = [1 if lab.split()[0] == "1" else 0 for lab in labels]
    return X, y, ["pass", "fail"], [100.0, 10.0]  # escape, false scrap


def load_ai4i():
    with zipfile.ZipFile(PRIOR / "ai4i.zip") as z:
        rows = list(csv.DictReader(
            io.StringIO(z.read("ai4i2020.csv").decode())))
    feats = ["Air temperature [K]", "Process temperature [K]",
             "Rotational speed [rpm]", "Torque [Nm]",
             "Tool wear [min]"]
    X = [[float(r[f]) for f in feats] for r in rows]
    y = [int(r["Machine failure"]) for r in rows]
    return X, y, ["run", "failure"], [50.0, 5.0]


def load_steel():
    labels = ["Pastry", "Z_Scratch", "K_Scatch", "Stains",
              "Dirtiness", "Bumps", "Other_Faults"]
    with zipfile.ZipFile(DATA / "steel.zip") as z:
        lines = z.read("Faults.NNA").decode().strip().splitlines()
    X, y = [], []
    for line in lines:
        vals = [float(v) for v in line.split()]
        X.append(vals[:27])
        y.append(max(range(7), key=lambda i: vals[27 + i]))
    # wrong-commit cost by true fault: Other_Faults dearer
    return X, y, labels, [50.0 if i == 6 else 20.0 for i in range(7)]


def load_robot_lp1():
    with zipfile.ZipFile(DATA / "robot.zip") as z:
        lines = z.read("lp1.data").decode().splitlines()
    X, y, labels = [], [], []
    current, feats = None, []
    for line in lines + [""]:
        stripped = line.strip()
        if stripped and not (stripped[0].isdigit()
                             or stripped[0] == "-"):
            if current is not None:
                X.append(feats)
                y.append(labels.index(current))
            current, feats = stripped, []
            if current not in labels:
                labels.append(current)
        elif stripped:
            feats += [float(v) for v in stripped.split()]
    if current is not None:
        X.append(feats)
        y.append(labels.index(current))
    return X, y, labels, [20.0] * len(labels)


DATASETS = {
    "secom": ("SECOM (real, UCI 179)", load_secom),
    "ai4i": ("AI4I 2020 (synthetic, UCI 601)", load_ai4i),
    "steel": ("Steel Plates Faults (real, UCI 198)", load_steel),
    "robot_lp1": ("Robot Execution Failures LP1 (real, UCI 138)",
                  load_robot_lp1),
}


def make_cases(model, X, y, labels, wrong_by_true):
    cases = []
    for x, gold in zip(X, y):
        p = nb_probs(model, x)
        top = max(range(len(p)), key=lambda i: p[i])
        costs = [0.0 if i == top else wrong_by_true[i]
                 for i in range(len(p))]
        cases.append(ActionCase(scores=p, labels=labels, gold=gold,
                                tier="costly", wrong_costs=costs,
                                ask_cost=1.0, stop_cost=3.0))
    return cases


def action_arm(name, loader):
    X, y, labels, wrong = loader()
    # binary wrong list is [escape, false_alarm]: cost when true
    # class is positive / negative respectively -> per-true list
    if len(labels) == 2:
        wrong_by_true = [wrong[1], wrong[0]]
    else:
        wrong_by_true = wrong
    (Xtr, ytr), (Xcal, ycal), (Xte, yte) = stratified_split(X, y, 0)
    model = fit_nb(Xtr, ytr)
    cal = make_cases(model, Xcal, ycal, labels, wrong_by_true)
    test = make_cases(model, Xte, yte, labels, wrong_by_true)

    def summarise(gate):
        out = evaluate_action(test, gate, n_boot=1000, seed=0)
        return {
            "gate_loss": out["gate_loss"],
            "always_commit_loss": out["always_commit_loss"],
            "delta": out["delta_vs_always_commit"],
            "delta_ci95": out["delta_ci95"],
            "action_rates": out["action_rates"],
            "wrong_commits_per_100": out["wrong_commits_per_100"],
            "calibration_blocked": out["calibration_blocked"],
            "test_calibration": {
                k: out["calibration"][k] for k in (
                    "verdict", "ece", "accuracy", "mean_top1",
                    "saturation_share", "n")},
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_gate = ActionGate()
        cal_report = raw_gate.check_calibration(cal)
        arm_a = summarise(raw_gate)

        require_gate = ActionGate(calibration="require")
        require_gate.check_calibration(cal)
        arm_b = summarise(require_gate)

        temp_gate = ActionGate()
        fit = temp_gate.fit_calibration(cal)
        arm_c = summarise(temp_gate)
    return {
        "dataset": name, "n": len(y), "n_cal": len(cal),
        "n_test": len(test), "classes": labels,
        "calibration_check_on_cal": {
            k: cal_report[k] for k in (
                "verdict", "ece", "accuracy", "mean_top1",
                "saturation_share", "saturated", "n")},
        "temperature_fitted_on_cal": fit["temperature"],
        "arm_a_raw_warn": arm_a,
        "arm_b_raw_require": arm_b,
        "arm_c_temperature": arm_c,
    }


def binary_probs(loader, seed=0):
    X, y, labels, _ = loader()
    (Xtr, ytr), (Xcal, ycal), (Xte, yte) = stratified_split(X, y, seed)
    model = fit_nb(Xtr, ytr)
    cal_p = [nb_probs(model, x)[1] for x in Xcal]
    test_p = [nb_probs(model, x)[1] for x in Xte]
    return cal_p, ycal, test_p, yte


def referral_arm(name, loader):
    cal_p, ycal, test_p, yte = binary_probs(loader, 0)
    single = {}
    for mode in ("point", "lower_bound"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate = ScreeningGate(fn_cost=100, fp_cost=5, ask_cost=1,
                                 sensitivity_floor=0.95,
                                 floor_mode=mode).fit(cal_p, ycal)
        single[mode] = {"fit": {k: gate.fit_report.get(k) for k in (
                            "feasible", "low", "high", "sensitivity",
                            "sensitivity_lower_bound", "ask_rate",
                            "positives", "reason")},
                        "test": {k: gate.evaluate(test_p, yte)[k]
                                 for k in ("sensitivity", "ask_rate",
                                           "loss", "fn", "positives",
                                           "meets_sensitivity_floor")}}
    repeats = {}
    for mode in ("point", "lower_bound"):
        rows = []
        for seed in range(20):
            cal_p, ycal, test_p, yte = binary_probs(loader, seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gate = ScreeningGate(
                    fn_cost=100, fp_cost=5, ask_cost=1,
                    sensitivity_floor=0.95,
                    floor_mode=mode).fit(cal_p, ycal)
            ev = gate.evaluate(test_p, yte)
            rows.append({"feasible": gate.fit_report["feasible"],
                         "floor_met": bool(
                             ev["meets_sensitivity_floor"]),
                         "sensitivity": ev["sensitivity"],
                         "ask_rate": ev["ask_rate"],
                         "loss": ev["loss"]})
        repeats[mode] = {
            "feasible_rate": sum(r["feasible"] for r in rows) / 20,
            "floor_met_rate": sum(r["floor_met"] for r in rows) / 20,
            "mean_sensitivity": sum(r["sensitivity"]
                                    for r in rows) / 20,
            "mean_ask_rate": sum(r["ask_rate"] for r in rows) / 20,
            "mean_loss": sum(r["loss"] for r in rows) / 20,
        }
    # Platt arm on seed-0 split: NLL / binary ECE on test
    cal_p, ycal, test_p, yte = binary_probs(loader, 0)
    platt = fit_platt(cal_p, ycal)
    cal_test_p = apply_platt(test_p, platt)

    def nll_ece(probs, gold):
        nll = -sum(math.log(max(p, 1e-15)) if g
                   else math.log(max(1 - p, 1e-15))
                   for p, g in zip(probs, gold)) / len(gold)
        bins = [[0, 0.0, 0] for _ in range(10)]
        for p, g in zip(probs, gold):
            b = bins[min(int(p * 10), 9)]
            b[0] += 1
            b[1] += p
            b[2] += g
        ece = sum(b[0] / len(gold) * abs(b[2] / b[0] - b[1] / b[0])
                  for b in bins if b[0])
        return {"nll": nll, "ece": ece}

    return {"dataset": name, "single_split": single,
            "repeats_20": repeats,
            "platt": {"a": platt["a"], "b": platt["b"],
                      "test_raw": nll_ece(test_p, yte),
                      "test_platt": nll_ece(cal_test_p, yte)}}


if __name__ == "__main__":
    out = {"action": {}, "referral": {}}
    for key, (name, loader) in DATASETS.items():
        out["action"][key] = action_arm(name, loader)
        print(key, "action done", flush=True)
    for key in ("ai4i", "secom"):
        name, loader = DATASETS[key]
        out["referral"][key] = referral_arm(name, loader)
        print(key, "referral done", flush=True)
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
