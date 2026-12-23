"""Perturbation calibration on deterministic black boxes.

Protocol frozen in PROTOCOL.md before this run. Pure-Python
multinomial Naive Bayes argmax is the deterministic system;
only its label is exposed to calibrate_perturbation. Data are
the gitignored caches from experiments/real-data-2026-12-22/;
no text is written to artefacts. $0, CPU, zero dependencies.

Run: python3 run.py
"""
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
REAL = os.path.join(REPO, "experiments", "real-data-2026-12-22")

from commit_or_ask import (  # noqa: E402
    STRENGTH_LADDER, calibrate_perturbation,
    markdown_perturbation_report, net_delta_l,
)

SEED = 20261222
TOKEN = re.compile(r"[a-z0-9']+")


class NBBlackBox:
    """Multinomial NB; predict() returns the argmax label only."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        cidx = {c: i for i, c in enumerate(self.classes)}
        counts = [Counter() for _ in self.classes]
        totals = [0] * len(self.classes)
        class_n = Counter(labels)
        vocab = set()
        for text, lab in zip(texts, labels):
            toks = TOKEN.findall(text.lower())
            counts[cidx[lab]].update(toks)
            totals[cidx[lab]] += len(toks)
            vocab.update(toks)
        v = len(vocab)
        n = len(labels)
        # score_c = logprior + ntok*log(alpha/(tot+alpha*V))
        #           + sum_tok count * log((cnt_c(tok)+alpha)/alpha)
        self._base = [
            (math.log(class_n[c] / n),
             math.log(self.alpha / (totals[i] + self.alpha * v)))
            for i, c in enumerate(self.classes)]
        self._weights = defaultdict(list)
        for i, counter in enumerate(counts):
            for tok, cnt in counter.items():
                self._weights[tok].append(
                    (i, math.log((cnt + self.alpha) / self.alpha)))
        return self

    def predict(self, text):
        toks = TOKEN.findall(text.lower())
        scores = [lp + len(toks) * unseen
                  for lp, unseen in self._base]
        for tok, cnt in Counter(toks).items():
            for i, w in self._weights.get(tok, ()):
                scores[i] += cnt * w
        return self.classes[max(range(len(scores)),
                                 key=lambda i: scores[i])]


def read_banking(fname):
    with open(os.path.join(REAL, "banking77", "data", fname),
              newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [(r["text"], r["category"]) for r in rows]


def read_agnews(fname):
    out = []
    with open(os.path.join(REAL, "agnews", "data", fname),
              newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            label, title, desc = row[0], row[1], row[2]
            out.append((title + " " + desc.replace("\\", " "),
                        label))
    return out


def sample(rows, n, seed=SEED):
    rng = random.Random(seed)
    picked = rng.sample(rows, n)
    return [t for t, _ in picked], [g for _, g in picked]


def sources():
    bank_train = read_banking("train.csv")
    bank_test = read_banking("test.csv")
    yield ("banking77", bank_train, sample(bank_test, 800),
           "NB on full train (10,003); 800 seeded test cases")

    ag_train_all = read_agnews("train.csv")
    rng = random.Random(SEED)
    ag_train = rng.sample(ag_train_all, 30000)
    ag_test = read_agnews("test.csv")
    yield ("agnews", ag_train, sample(ag_test, 1000),
           "NB on seeded 30,000 train rows; 1,000 seeded test cases")

    with open(os.path.join(REAL, "fever", "data",
                           "fever_sample.json"),
              encoding="utf-8") as fh:
        fever = json.load(fh)
    fever_train = [(r["claim"], r["label"]) for r in fever["train"]]
    fever_val = [(r["claim"], r["label"])
                 for r in fever["validation"]]
    yield ("fever_claim_only", fever_train, sample(fever_val, 800),
           "NB on 6,000 train claims, evidence ignored; "
           "800 seeded validation claims")


def main():
    results = {"seed": SEED, "ladder": list(STRENGTH_LADDER),
               "sources": {}}
    report_lines = [
        "# Perturbation calibration validation (2026-12-22)",
        "",
        "Protocol frozen in PROTOCOL.md before the run. "
        "Deterministic black box = pure-Python Naive Bayes "
        "argmax, label only. n_samples=5, budget door "
        "ask_budget=0.10 priced at cost_ratio=20, gate dL is "
        "split-half held-out point estimate (negative is good).",
        "",
    ]
    for name, train, (inputs, gold), note in sources():
        t0 = time.time()
        box = NBBlackBox().fit([t for t, _ in train],
                               [g for _, g in train])
        arms = ["mixed"] + (["word_dropout"]
                            if name in ("banking77", "agnews")
                            else [])
        results["sources"][name] = {"note": note, "arms": {}}
        for kind in arms:
            rep = calibrate_perturbation(
                box.predict, inputs, gold,
                strengths=STRENGTH_LADDER, kind=kind,
                n_samples=5, seed=SEED)
            # Net dL at two call prices, from the gross row.
            for row in rep["rows"]:
                if row["gate"] is not None:
                    row["gate"]["net_delta_l_call_0.01"] = \
                        net_delta_l(row["gate"]["delta_l"], 5, 0.01)
                    row["gate"]["net_delta_l_call_0.1"] = \
                        net_delta_l(row["gate"]["delta_l"], 5, 0.1)
            results["sources"][name]["arms"][kind] = rep
            orig_acc = rep["rows"][0]["original_accuracy"]
            report_lines += [
                "## %s — kind=%s" % (name, kind),
                "",
                "%s. Original accuracy %.3f. %s"
                % (note, orig_acc,
                   markdown_perturbation_report(rep)),
            ]
            rec = rep["recommendation"]
            print("%s/%s: %s strength=%s floor=%s (%.1fs)"
                  % (name, kind, rec["verdict"], rec["strength"],
                     rec.get("floor"), time.time() - t0),
                  flush=True)
    report_lines += [
        "## Reading (written from the tables above)",
        "",
        "- **BANKING77 (short texts, 77 labels, acc 0.775): "
        "usable band exists.** Mixed recommends strength 0.10 "
        "(unanimous 0.866, flip 0.055, AUROC 0.705, budget "
        "dL -0.740 at ask 0.060; net -0.700 at call cost 0.01 "
        "asks, -0.340 at 0.1). AUROC keeps rising to 0.829 at "
        "0.30, but flip rate quadruples (0.228) and perturbed "
        "accuracy drops 0.059 — the weakest-usable rule trades "
        "ranking power for measuring the case rather than the "
        "perturbation; a deployer who prices AUROC over flip "
        "rate can pick a stronger rung inside the usable band "
        "with eyes open. At 0.45+ the budget door collapses to "
        "dL 0 / ask 0 despite AUROC 0.72-0.82: agreement takes "
        "only n+1 values, >10% of calibration cases tie at the "
        "lowest value, and the budget threshold undershoots to "
        "asking nobody. AUROC-usable is not gate-usable; read "
        "the achieved ask rate. Destruction criteria fire at "
        "0.60 (accuracy drop 0.281).",
        "- **AG News (long texts, 4 labels, acc 0.899): usable, "
        "but only strong.** Nothing below 0.45 moves the system "
        "enough (unanimous 0.922 at 0.30); 0.45 gives AUROC "
        "0.673, flip 0.056, dL -0.416 (net -0.376 at call cost "
        "0.01, -0.016 at 0.1 — resampling cost nearly eats it). "
        "Even 0.80 is not destructive (flip 0.131): long "
        "redundant text absorbs crude perturbation. The "
        "recommended strength differs 4.5x between sources — "
        "there is no universal strength; calibration per system "
        "is the point.",
        "- **FEVER claim-only (acc 0.480): honest no-signal "
        "floor.** Perturbation moves the system plenty (flip "
        "0.477 at 0.80, unanimous 0.125) but disagreement never "
        "ranks errors (AUROC 0.526-0.558 at every strength). "
        "Verdict `auroc_never_reaches`. Note the budget dL is "
        "still negative (-0.4 to -0.98): at cost_ratio=20, "
        "asking on any subset with >5% errors saves loss, so "
        "negative dL alone is not evidence of signal — the "
        "AUROC criterion is what refuses this floor. A weak "
        "system whose errors are not stability-shaped gets no "
        "score-free signal from this family; that is a finding, "
        "not a tuning failure.",
        "- **Kind sensitivity:** word_dropout alone recommends "
        "0.05 on BANKING77 (AUROC 0.633, weaker than mixed at "
        "its rung) and the same 0.45 on AG News (AUROC 0.703). "
        "Family matters at the weak end; the ladder verdict "
        "(usable vs floor) did not flip here, but that is two "
        "sources, not a law.",
        "- **Limits:** NB argmax on text, crude perturbations, "
        "one seed, split-half dL point estimates without "
        "intervals, AUROC descriptive on all cases. A usable "
        "strength here does not transfer to LLM/vendor systems; "
        "it shows the calibration routine finds a band where "
        "one exists on real deterministic systems and refuses "
        "where none does. Paraphrase-based variation on a live "
        "system remains unproven.",
        "",
    ]
    with open(os.path.join(HERE, "results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, default=str)
    with open(os.path.join(HERE, "REPORT.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(report_lines))
    print("wrote results.json and REPORT.md")


if __name__ == "__main__":
    main()
