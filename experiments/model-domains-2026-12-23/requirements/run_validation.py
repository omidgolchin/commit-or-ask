"""Requirements-door validation. Protocol: PROTOCOL.md (frozen
before run). Data downloaded separately into data/ (not
redistributed): PROMISE nfr.tar (Zenodo 268542), NICE csv
(Zenodo 14590935), PURE requirements-xml.zip (Zenodo 1414117).
Experiment-only multinomial NB; library fits no classifier.
"""
import csv
import io
import json
import math
import pathlib
import random
import re
import sys
import tarfile
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]
                       / "src"))
from commit_or_ask.requirements import (  # noqa: E402
    RequirementCase, RequirementGate, TradespaceCandidate,
    select_tradespace, standards_mapping, vagueness_scan)

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
WORD = re.compile(r"[a-z][a-z\-']+")


def tokens(text):
    return WORD.findall(text.lower())


class NB:
    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        counts = {c: Counter() for c in self.classes}
        totals = Counter()
        docs = Counter(labels)
        vocab = set()
        for text, label in zip(texts, labels):
            for tok in tokens(text):
                counts[label][tok] += 1
                totals[label] += 1
                vocab.add(tok)
        self.counts, self.totals, self.vocab = counts, totals, vocab
        n = len(labels)
        self.log_prior = {c: math.log(docs[c] / n)
                          for c in self.classes}
        return self

    def scores(self, text):
        toks = tokens(text)
        out = {}
        for c in self.classes:
            denom = self.totals[c] + len(self.vocab)
            lp = self.log_prior[c] + sum(
                math.log((self.counts[c][t] + 1) / denom)
                for t in toks)
            out[c] = lp
        return out  # logits; RequirementGate softmaxes


def load_promise():
    tar = tarfile.open(DATA / "nfr.tar")
    raw = tar.extractfile("nfr/nfr.arff").read().decode(
        errors="replace")
    rows = []
    in_data = False
    for line in raw.splitlines():
        if line.strip().upper() == "@DATA":
            in_data = True
            continue
        if not in_data or not line.strip():
            continue
        m = re.match(r"(\d+),'(.*)',([A-Z]+)\s*$", line.strip(),
                     re.S)
        if not m:  # multi-line text rows: accumulate crudely
            if rows:
                rows[-1]["text"] += " " + line.strip()
            continue
        rows.append({"project": int(m.group(1)),
                     "text": m.group(2), "gold": m.group(3)})
    return rows


def stratified_split(rows, seed=0):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["gold"]].append(i)
    train, test = [], []
    for idxs in by.values():
        rng.shuffle(idxs)
        half = len(idxs) // 2
        train += idxs[:half]
        test += idxs[half:]
    return train, test


def cases_for(nb, rows):
    return [RequirementCase(scores=nb.scores(r["text"]),
                            text=r["text"], gold=r["gold"])
            for r in rows]


def loss_of(decisions, cases, wrong=10.0, ask=1.0,
            safety=frozenset(("SE", "L")), mult=2.0):
    total = 0.0
    for d, c in zip(decisions, cases):
        if d == "ask":
            total += ask
        elif d != c.gold:
            total += wrong * (mult if c.gold in safety
                              or d in safety else 1.0)
    return total / len(cases)


def arm(cases_cal, cases_test, wrong=10.0, override=2, bootstrap=True):
    gate = RequirementGate(wrong_cost=wrong, ask_cost=1.0,
                           vagueness_override=override)
    gate.fit(cases_cal)
    decisions = []
    for c in cases_test:
        d = gate.decide(c)
        decisions.append(d["committed_type"]
                         if d["action"] == "commit" else "ask")
    ev = gate.evaluate(cases_test)
    always = [max(c.scores, key=c.scores.get) for c in cases_test]
    ask_rate = ev["ask_rate"]
    rng = random.Random(0)
    rand_losses = []
    for _ in range(500):
        dec = ["ask" if rng.random() < ask_rate else a
               for a in always]
        rand_losses.append(loss_of(dec, cases_test, wrong))
    rand_losses.sort()
    # bootstrap gate - always-commit per-case loss diff
    def per_case(dec, c):
        if dec == "ask":
            return 1.0
        if dec != c.gold:
            return wrong * (2.0 if c.gold in ("SE", "L")
                            or dec in ("SE", "L") else 1.0)
        return 0.0
    diffs = [per_case(d, c) - per_case(a, c)
             for d, a, c in zip(decisions, always, cases_test)]
    boot = []
    for _ in range(2000 if bootstrap else 0):
        boot.append(sum(rng.choice(diffs)
                        for _ in diffs) / len(diffs))
    boot.sort()
    return {
        "threshold": gate.threshold, "mean_loss": ev["mean_loss"],
        "ask_rate": ask_rate,
        "wrong_commit_rate": ev["wrong_commit_rate"],
        "committed_accuracy": ev["committed_accuracy"],
        "always_commit_loss": loss_of(always, cases_test, wrong),
        "always_commit_wrong_rate":
            ev["always_commit_wrong_rate"],
        "always_ask_loss": 1.0,
        "random_matched_median_loss":
            rand_losses[len(rand_losses) // 2],
        "gate_minus_always_ci95": [boot[50], boot[1950]] if boot else None,
        "asks_by_reason": ev["asks_by_reason"], "n_test":
            len(cases_test)}


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    out = {}
    rows = load_promise()
    out["promise_n"] = len(rows)
    out["promise_labels"] = dict(Counter(r["gold"] for r in rows))
    train_idx, test_idx = stratified_split(rows)
    train = [rows[i] for i in train_idx]
    test = [rows[i] for i in test_idx]
    nb = NB().fit([r["text"] for r in train],
                  [r["gold"] for r in train])
    cal, held = cases_for(nb, train), cases_for(nb, test)
    out["promise_split_full"] = arm(cal, held)
    out["promise_split_margin_only"] = arm(cal, held,
                                           override=None)
    out["promise_cost_grid"] = {
        str(w): arm(cal, held, wrong=w, bootstrap=False)["mean_loss"]
        for w in (3, 10, 30)}
    out["promise_cost_grid_always"] = {
        str(w): arm(cal, held, wrong=w, bootstrap=False)["always_commit_loss"]
        for w in (3, 10, 30)}
    # vagueness signal on held-out
    flags = [vagueness_scan(c.text)["flag_count"] for c in held]
    errors = [max(c.scores, key=c.scores.get) != c.gold
              for c in held]
    out["vagueness_auroc_vs_error"] = auroc(flags, errors)
    out["error_by_flags"] = {
        k: {"n": sum(1 for f in flags if cond(f)),
            "error_rate": (
                sum(e for f, e in zip(flags, errors) if cond(f))
                / max(1, sum(1 for f in flags if cond(f))))}
        for k, cond in (("0", lambda f: f == 0),
                        ("1", lambda f: f == 1),
                        (">=2", lambda f: f >= 2))}
    # leave-one-project-out
    pooled_dec, pooled_cases = [], []
    for project in sorted({r["project"] for r in rows}):
        tr = [r for r in rows if r["project"] != project]
        te = [r for r in rows if r["project"] == project]
        m = NB().fit([r["text"] for r in tr],
                     [r["gold"] for r in tr])
        g = RequirementGate(wrong_cost=10.0, ask_cost=1.0)
        g.fit(cases_for(m, tr))
        for c in cases_for(m, te):
            d = g.decide(c)
            pooled_dec.append(d["committed_type"]
                              if d["action"] == "commit"
                              else "ask")
            pooled_cases.append(c)
    always = [max(c.scores, key=c.scores.get)
              for c in pooled_cases]
    out["promise_lopo"] = {
        "mean_loss": loss_of(pooled_dec, pooled_cases),
        "always_commit_loss": loss_of(always, pooled_cases),
        "ask_rate": pooled_dec.count("ask") / len(pooled_dec),
        "always_commit_wrong_rate":
            sum(a != c.gold for a, c in zip(always, pooled_cases))
            / len(pooled_cases), "n": len(pooled_cases)}
    # NICE binary functional vs quality
    nice = list(csv.DictReader(io.StringIO(
        (DATA / "nice.csv").read_text(encoding="utf-8-sig"))))
    quality_cols = [c for c in nice[0]
                    if c not in ("ProjectID", "RequirementText",
                                 "IsFunctional", "IsQuality")]
    multi = sum(1 for r in nice
                if sum(int(r[c]) for c in quality_cols) >= 2)
    binary = []
    excluded = 0
    for r in nice:
        f, q = int(r["IsFunctional"]), int(r["IsQuality"])
        if f == q:
            excluded += 1
            continue
        binary.append({"text": r["RequirementText"],
                       "gold": "functional" if f else "quality"})
    tr_i, te_i = stratified_split(binary)
    tr = [binary[i] for i in tr_i]
    te = [binary[i] for i in te_i]
    m = NB().fit([r["text"] for r in tr], [r["gold"] for r in tr])
    out["nice"] = {"n": len(nice), "multi_quality_label": multi,
                   "binary_excluded_both_or_neither": excluded,
                   "binary_arm": arm(cases_for(m, tr),
                                     cases_for(m, te))}
    # PURE prevalence (unlabelled; no accuracy claim)
    zf = zipfile.ZipFile(DATA / "pure-xml.zip")
    sentences, kind_counts, examples = 0, Counter(), defaultdict(list)
    for name in zf.namelist():
        if not name.endswith(".xml") or "__MACOSX" in name:
            continue
        root = ET.fromstring(zf.read(name))
        for el in root.iter():
            if el.tag.split("}")[-1] == "req":
                text = "".join(el.itertext()).strip()
                if len(text) < 20:
                    continue
                sentences += 1
                scan = vagueness_scan(text)
                for flag in scan["flags"]:
                    kind_counts[flag["kind"]] += 1
                    if len(examples[flag["kind"]]) < 3:
                        examples[flag["kind"]].append(text[:180])
    out["pure"] = {"sentences_scanned": sentences,
                   "flags_per_100_sentences": {
                       k: round(100 * v / max(1, sentences), 2)
                       for k, v in kind_counts.items()},
                   "examples": dict(examples)}
    # synthetic mechanics (labelled)
    out["mechanics"] = {
        "safety_close_call": standards_mapping(
            {"ISO25119": 0.80, "ISO11783": 0.75},
            safety_clauses={"ISO25119"})["action"],
        "below_floor": standards_mapping(
            {"ISO11783": 0.30})["action"],
        "clear_map": standards_mapping(
            {"ISO11783": 0.90, "ISO4254": 0.40})["action"],
        "tradespace_close": select_tradespace(
            [TradespaceCandidate(10, 1, label="A"),
             TradespaceCandidate(9.9, 3, label="B")],
            ask_cost=0.1)["action"],
        "tradespace_clear": select_tradespace(
            [TradespaceCandidate(20, 0.5, label="A"),
             TradespaceCandidate(9, 1, label="B")],
            ask_cost=0.1)["action"],
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:6000])


if __name__ == "__main__":
    main()
