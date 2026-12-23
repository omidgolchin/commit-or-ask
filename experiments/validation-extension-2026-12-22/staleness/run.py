"""Staleness validation on REAL time-split data (2026-12-22).

Protocol frozen in PROTOCOL.md before this run. Three timestamped
corpora (Amazon Digital Music reviews, arXiv abstracts via the HF
metadata snapshot, Reuters-21578), classifier trained on an old
period and frozen, calibration fresh vs age-labelled, test on the
newest period. Ages are observed calendar time since training;
nothing is simulated except the age-permutation control.

Writes results.json and REPORT.md here; downloads (only what is
missing) into data/ (gitignored). Run: python3 run.py
"""
import collections
import datetime
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import warnings
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from commit_or_ask import Gate, evaluate, triage  # noqa: E402
from commit_or_ask.staleness import (  # noqa: E402
    age_report, age_weighted_cases, stale_triage)

warnings.filterwarnings("ignore")
SEED_BOOT = 20261222
SEED_PERM = 20261223
N_BOOT = 2000
N_PERM = 200
TOKEN = re.compile(r"[a-z][a-z0-9]{2,}")


def tokenize(text):
    return TOKEN.findall(text.lower())


def systematic_cap(rows, cap):
    """Every k-th row (rows pre-sorted by date); preserves mix."""
    if cap is None or len(rows) <= cap:
        return rows
    idx = [int(i * len(rows) / cap) for i in range(cap)]
    return [rows[i] for i in idx]


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return "cached"
    tmp = path + ".part"
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent":
                              "commit-or-ask-validation/0.1"})
            with urllib.request.urlopen(req, timeout=300) as r, \
                    open(tmp, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            os.replace(tmp, path)
            return "downloaded"
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- data
# Each loader returns (labels, periods, meta) where periods maps
# name -> list of (date, label_index, text), sorted by date.

def load_amazon():
    url = ("https://mcauleylab.ucsd.edu/public_datasets/data/"
           "amazon_2023/raw/review_categories/"
           "Digital_Music.jsonl.gz")
    path = os.path.join(DATA, "digital_music.jsonl.gz")
    status = download(url, path)
    spans = {"train": (2008, 2013), "cal_fresh": (2013, 2014),
             "cal_age": (2015, 2019), "test": (2020, 2024)}
    caps = {"train": 12000, "cal_fresh": 6000,
            "cal_age": 8000, "test": 8000}
    periods = {k: [] for k in spans}
    dropped = collections.Counter()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            rating = d.get("rating")
            if rating == 3:
                dropped["rating3"] += 1
                continue
            date = datetime.datetime.fromtimestamp(
                d["timestamp"] / 1000, datetime.timezone.utc)
            period = None
            for name, (y0, y1) in spans.items():
                if y0 <= date.year < y1:
                    period = name
            if period is None:
                dropped["outside_periods"] += 1
                continue
            text = ((d.get("title") or "") + " "
                    + (d.get("text") or ""))
            if len(tokenize(text)) < 3:
                dropped["too_short"] += 1
                continue
            periods[period].append(
                (date, 1 if rating >= 4 else 0, text))
    for name in periods:
        periods[name].sort(key=lambda r: r[0])
        periods[name] = systematic_cap(periods[name], caps[name])
    meta = {"source": url, "download": status,
            "bytes": os.path.getsize(path), "sha256": sha256(path),
            "dropped": dict(dropped),
            "label_rule": "rating>=4 positive, <=2 negative, "
                          "3 dropped"}
    return ["negative", "positive"], periods, meta


ARXIV_CATS = ["cs.AI", "cs.CL", "cs.CV", "cs.LG"]
ARXIV_YEARS = {"train": [2012, 2013, 2014, 2015],
               "cal_fresh": [2016],
               "cal_age": [2017, 2018, 2019, 2020],
               "test": [2021, 2022, 2023, 2024]}
ARXIV_CAPS = {"train": 250, "cal_fresh": 250,
              "cal_age": 200, "test": 250}


def arxiv_filter(cat, year, offset, length):
    where = ("(\"categories\"='%s' OR \"categories\" LIKE '%s %%') "
             "AND \"id\" LIKE '%02d%%'" % (cat, cat, year % 100))
    url = ("https://datasets-server.huggingface.co/filter?"
           + urllib.parse.urlencode({
               "dataset": "librarian-bots/arxiv-metadata-snapshot",
               "config": "default", "split": "train",
               "where": where, "offset": offset,
               "length": length}))
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent":
                              "commit-or-ask-validation/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(30, 2 * 2 ** attempt))


def arxiv_cell(period, year, cat):
    first = arxiv_filter(cat, year, 0, 1)
    total = first["num_rows_total"]
    offsets = sorted({0, max(0, (total - 100) // 2),
                      max(0, total - 100)})
    seen = {}
    for off in offsets:
        page = arxiv_filter(cat, year, off, 100)
        for entry in page["rows"]:
            row = entry["row"]
            seen[row["id"]] = row
    cell = []
    for row in seen.values():
        created = row["versions"][0]["created"]
        date = datetime.datetime.strptime(
            created, "%a, %d %b %Y %H:%M:%S %Z"
        ).replace(tzinfo=datetime.timezone.utc)
        cell.append({"period": period, "year": year, "cat": cat,
                     "id": row["id"], "date": date.isoformat(),
                     "text": row["title"] + " " + row["abstract"]})
    cell.sort(key=lambda r: r["date"])
    cell = systematic_cap(cell, ARXIV_CAPS[period])
    print("arxiv %s %d %s total=%d kept=%d"
          % (period, year, cat, total, len(cell)), flush=True)
    return cell


def load_arxiv():
    import concurrent.futures
    cache = os.path.join(DATA, "arxiv_cache.jsonl")
    rows = []
    if os.path.exists(cache) and os.path.getsize(cache) > 0:
        with open(cache, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
    done = {(r["period"], r["year"], r["cat"]) for r in rows}
    todo = [(period, year, cat)
            for period, years in ARXIV_YEARS.items()
            for year in years for cat in ARXIV_CATS
            if (period, year, cat) not in done]
    if todo:
        status = "queried (%d/%d cells from cache)" % (
            len(done), len(done) + len(todo))
        # Cells fetched in parallel (4 workers); sampling per
        # cell is exactly as protocolled. Each finished cell is
        # appended to the cache so an interrupted run resumes.
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            futures = {pool.submit(arxiv_cell, p, y, c): (p, y, c)
                       for p, y, c in todo}
            for future in concurrent.futures.as_completed(futures):
                cell = future.result()
                rows.extend(cell)
                with open(cache, "a", encoding="utf-8") as fh:
                    for row in cell:
                        fh.write(json.dumps(row) + "\n")
    else:
        status = "cached"
    # Period is assigned by actual v1 submission year, not the
    # queried id-prefix year: arXiv ids encode announcement
    # month, so e.g. a 1701 id can have a Dec 2016 (or, once,
    # Nov 2015) v1 date. Reassigning by date keeps the split a
    # clean time split and ages non-negative; cases whose v1
    # year falls in no period are dropped and counted.
    period_by_year = {year: period
                      for period, years in ARXIV_YEARS.items()
                      for year in years}
    periods = {k: [] for k in ARXIV_YEARS}
    dropped_outside = 0
    for row in rows:
        date = datetime.datetime.fromisoformat(row["date"])
        period = period_by_year.get(date.year)
        if period is None:
            dropped_outside += 1
            continue
        periods[period].append(
            (date, ARXIV_CATS.index(row["cat"]), row["text"]))
    for name in periods:
        periods[name].sort(key=lambda r: r[0])
    meta = {"source": "HF datasets-server /filter on "
                      "librarian-bots/arxiv-metadata-snapshot "
                      "(CC0); export.arxiv.org API rate-limited "
                      "(429) on 2026-12-22",
            "download": status, "cache_rows": len(rows),
            "dropped_v1_year_outside_periods": dropped_outside,
            "sampling": "per category-year: pages at offset "
                        "0/middle/end, dedup, sort by v1 date, "
                        "systematic cap; classes balanced by "
                        "design except early cs.CL cells below "
                        "cap (kept whole)"}
    return list(ARXIV_CATS), periods, meta


REUTERS_TOP8 = ["earn", "acq", "crude", "trade", "money-fx",
                "interest", "money-supply", "ship"]


def load_reuters():
    url = ("https://archive.ics.uci.edu/static/public/137/"
           "reuters+21578+text+categorization+collection.zip")
    path = os.path.join(DATA, "reuters21578.zip")
    status = download(url, path)
    spans = {"train": (1987, 3), "cal_fresh": (1987, 4),
             "cal_age": (1987, 6), "test": (1987, 10)}
    periods = {k: [] for k in spans}
    dropped = collections.Counter()
    with zipfile.ZipFile(path) as zf:
        blob = zf.read("reuters21578.tar.gz")
    tf = tarfile.open(fileobj=io.BytesIO(blob))
    for member in tf.getmembers():
        if not member.name.endswith(".sgm"):
            continue
        txt = tf.extractfile(member).read().decode("latin-1")
        for doc in re.findall(r"<REUTERS.*?</REUTERS>", txt, re.S):
            dm = re.search(r"<DATE>([^<]+)</DATE>", doc)
            tm = re.search(r"<TOPICS>(.*?)</TOPICS>", doc, re.S)
            tops = (re.findall(r"<D>([^<]+)</D>", tm.group(1))
                    if tm else [])
            if len(tops) != 1 or tops[0] not in REUTERS_TOP8:
                dropped["not_single_top8"] += 1
                continue
            if not dm:
                dropped["no_date"] += 1
                continue
            date = datetime.datetime.strptime(
                dm.group(1).strip().split(".")[0],
                "%d-%b-%Y %H:%M:%S").replace(
                    tzinfo=datetime.timezone.utc)
            period = None
            for name, (y, m) in spans.items():
                if (date.year, date.month) == (y, m):
                    period = name
            if period is None:
                dropped["outside_periods"] += 1
                continue
            title = re.search(r"<TITLE>(.*?)</TITLE>", doc, re.S)
            body = re.search(r"<BODY>(.*?)</BODY>", doc, re.S)
            text = ((title.group(1) if title else "") + " "
                    + (body.group(1) if body else ""))
            if len(tokenize(text)) < 10:
                dropped["too_short"] += 1
                continue
            periods[period].append(
                (date, REUTERS_TOP8.index(tops[0]), text))
    for name in periods:
        periods[name].sort(key=lambda r: r[0])
    meta = {"source": url, "download": status,
            "bytes": os.path.getsize(path), "sha256": sha256(path),
            "dropped": dict(dropped),
            "label_rule": "single-topic stories, top-8 topics"}
    return list(REUTERS_TOP8), periods, meta


DATASETS = {
    "amazon_digital_music": {
        "loader": load_amazon,
        "reference": datetime.datetime(
            2013, 1, 1, tzinfo=datetime.timezone.utc),
        "unit": "years", "unit_days": 365.25,
        "age_bins": [0, 1, 2, 4, 6, 8, 11.5],
        "period_labels": {"train": "2008-2012",
                          "cal_fresh": "2013",
                          "cal_age": "2015-2018",
                          "test": "2020-2023"}},
    "arxiv_abstracts": {
        "loader": load_arxiv,
        "reference": datetime.datetime(
            2016, 1, 1, tzinfo=datetime.timezone.utc),
        "unit": "years", "unit_days": 365.25,
        "age_bins": [0, 1, 2, 4, 6, 9.5],
        "period_labels": {"train": "2012-2015",
                          "cal_fresh": "2016",
                          "cal_age": "2017-2020",
                          "test": "2021-2024"}},
    "reuters21578": {
        "loader": load_reuters,
        "reference": datetime.datetime(
            1987, 4, 1, tzinfo=datetime.timezone.utc),
        "unit": "months", "unit_days": 30.4375,
        "age_bins": [0, 1, 2, 3, 6, 7.5],
        "period_labels": {"train": "Mar 1987",
                          "cal_fresh": "Apr 1987",
                          "cal_age": "Jun 1987",
                          "test": "Oct 1987"}},
}


# ------------------------------------------------------------ classifier
def build_vocab(texts, min_df=5, cap=12000):
    df = collections.Counter()
    for text in texts:
        df.update(set(tokenize(text)))
    terms = [t for t, c in df.items() if c >= min_df]
    terms.sort(key=lambda t: (-df[t], t))
    terms = terms[:cap]
    vocab = {t: i for i, t in enumerate(sorted(terms))}
    idf = np.array([math.log((1 + len(texts)) / (1 + df[t])) + 1.0
                    for t in sorted(terms)])
    return vocab, idf


def tfidf_matrix(texts, vocab, idf):
    rows, cols, vals = [], [], []
    for i, text in enumerate(texts):
        for tok, n in collections.Counter(tokenize(text)).items():
            j = vocab.get(tok)
            if j is not None:
                rows.append(i)
                cols.append(j)
                vals.append(1.0 + math.log(n))
    X = sparse.csr_matrix((vals, (rows, cols)),
                          shape=(len(texts), len(vocab)))
    X = X.multiply(idf).tocsr()
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1.0
    return X.multiply(1.0 / norms[:, None]).tocsr()


def fit_logistic(X, y, n_classes):
    """Multinomial logistic, sum NLL + 0.5||W||^2, L-BFGS-B."""
    n, v = X.shape
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0

    def objective(params):
        W = params[:v * n_classes].reshape(v, n_classes)
        b = params[v * n_classes:]
        logits = X @ W + b
        logits = np.asarray(logits)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        P = exp / exp.sum(axis=1, keepdims=True)
        nll = -np.log(np.maximum(P[np.arange(n), y], 1e-300)).sum()
        loss = nll + 0.5 * float((W * W).sum())
        G = np.asarray(X.T @ (P - Y)) + W
        grad = np.concatenate([G.ravel(), (P - Y).sum(axis=0)])
        return loss, grad

    result = minimize(objective, np.zeros(v * n_classes + n_classes),
                      jac=True, method="L-BFGS-B",
                      options={"maxiter": 300})
    W = result.x[:v * n_classes].reshape(v, n_classes)
    b = result.x[v * n_classes:]
    return W, b, {"success": bool(result.success),
                  "nit": int(result.nit),
                  "final_loss": float(result.fun)}


def predict_probs(X, W, b):
    logits = np.asarray(X @ W + b)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


# --------------------------------------------------------------- metrics
def margins_of(probs):
    s = np.sort(probs, axis=1)
    return s[:, -1] - s[:, -2] if probs.shape[1] > 1 else s[:, -1]


def auroc_from_margin(margin, wrong):
    """P(margin_wrong < margin_right) + 0.5 ties (error ranking)."""
    _, inverse, counts = np.unique(
        margin, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    starts = ends - counts
    ranks = 0.5 * (starts[inverse] + ends[inverse] - 1) + 1.0
    n_wrong = int(wrong.sum())
    n_right = len(wrong) - n_wrong
    if n_wrong == 0 or n_right == 0:
        return None
    # Lower margin should mean wrong: rank wrong cases ascending.
    return float(1.0 - (ranks[wrong].sum()
                        - n_wrong * (n_wrong + 1) / 2)
                 / (n_wrong * n_right))


def delta_l(ask_mask, wrong, cost=20.0):
    loss = np.where(ask_mask, 1.0, np.where(wrong, cost, 0.0))
    return float(loss.mean() - cost * wrong.mean())


def gate_numbers(cal_cases, cal_gold, test_cases, test_gold):
    gate = Gate(signal="margin", cost_ratio=20,
                score_type="probabilities")
    gate.fit(cal_cases, cal_gold, ask_budget=0.10)
    result = evaluate(gate, test_cases, test_gold,
                      threshold_names=["ask_budget=0.1"], n_boot=0)
    priced = result["by_cost_ratio"][20.0]
    budget = result["by_threshold"]["ask_budget=0.1"]
    return {
        "auroc": result["auroc"],
        "error_rate": result["error_rate_always_commit"],
        "delta_L_cost20": priced["delta_L"],
        "ask_rate_cost20": priced["ask_rate"],
        "always_ask_cost20": priced["always_ask"],
        "delta_L_budget10": budget["delta_L"],
        "ask_rate_budget10": budget["ask_rate"],
        "always_ask_budget10": budget["always_ask"],
        "threshold_budget10": gate.named_thresholds["ask_budget=0.1"],
        "threshold_cost20": gate.thresholds[20.0],
    }


def matched_ask(margin, wrong, frac=0.10):
    k = int(math.ceil(frac * len(margin)))
    asked = np.zeros(len(margin), dtype=bool)
    asked[np.argsort(margin, kind="mergesort")[:k]] = True
    return {"k": k, "ask_rate": float(asked.mean()),
            "delta_L": delta_l(asked, wrong),
            "asked_error_rate": float(wrong[asked].mean())}


def bootstrap_diffs(test_probs, test_gold, test_ages, half_life,
                    arms_thresholds):
    """Paired bootstrap over test cases.

    arms_thresholds: {arm_name: (margin_array, budget_threshold,
    cost_threshold)}; diffs are each non-plain arm minus plain,
    plus AUROC and matched-ask diffs for weighted-primary.
    Thresholds held fixed (calibration noise excluded).
    """
    rng = np.random.default_rng(SEED_BOOT)
    n = len(test_gold)
    pred = test_probs.argmax(axis=1)
    wrong = (pred != np.asarray(test_gold))
    plain_margin = margins_of(test_probs)
    # Margin scales exactly by the decay weight (library docs).
    weighted_margin = plain_margin * 0.5 ** (
        np.asarray(test_ages) / half_life)
    diffs = collections.defaultdict(list)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        w = wrong[idx]
        if w.all() or not w.any():
            continue
        diffs["auroc_weighted_minus_plain"].append(
            auroc_from_margin(weighted_margin[idx], w)
            - auroc_from_margin(plain_margin[idx], w))
        diffs["matched_delta_L_weighted_minus_plain"].append(
            matched_ask(weighted_margin[idx], w)["delta_L"]
            - matched_ask(plain_margin[idx], w)["delta_L"])
        base = {}
        for arm, (margin, thr_b, thr_c) in arms_thresholds.items():
            base[arm] = (
                delta_l(margin[idx] < thr_b, w),
                delta_l(margin[idx] < thr_c, w))
        for arm in arms_thresholds:
            if arm.endswith("_plain"):
                continue
            plain_arm = arm.rsplit("_weighted", 1)[0] + "_plain" \
                if "_weighted" in arm else None
            if plain_arm in base:
                diffs[arm + "_budget_delta_L_diff"].append(
                    base[arm][0] - base[plain_arm][0])
                diffs[arm + "_cost20_delta_L_diff"].append(
                    base[arm][1] - base[plain_arm][1])
    out = {}
    for name, values in diffs.items():
        arr = np.array(values)
        out[name] = {"mean": float(arr.mean()),
                     "ci95": [float(np.percentile(arr, 2.5)),
                              float(np.percentile(arr, 97.5))],
                     "n_boot_used": int(len(arr))}
    return out


def permutation_control(test_probs, test_gold, test_ages, half_life,
                        cal_probs, cal_gold, cal_ages,
                        observed):
    rng = np.random.default_rng(SEED_PERM)
    pred = test_probs.argmax(axis=1)
    wrong = (pred != np.asarray(test_gold))
    plain_margin = margins_of(test_probs)
    plain_auroc = auroc_from_margin(plain_margin, wrong)
    plain_matched = matched_ask(plain_margin, wrong)["delta_L"]
    cal_margin = margins_of(cal_probs)

    def budget_delta(cal_m, test_m):
        # Gate's budget-threshold rule on margins: highest cut
        # whose calibration ask rate (margin < cut) fits 0.10,
        # tied groups committing together. Margin scales exactly
        # by the decay weight, so weighted margins are plain
        # margins times w(age); this is checked against the
        # library-computed observed value below.
        values, counts = np.unique(cal_m, return_counts=True)
        asked_before = np.concatenate(
            ([0], np.cumsum(counts)[:-1]))
        fits = asked_before / len(cal_m) <= 0.10
        thr = values[fits][-1] if fits.any() else values[0] - 1e-9
        return delta_l(test_m < thr, wrong)

    check = budget_delta(
        cal_margin * 0.5 ** (np.asarray(cal_ages) / half_life),
        plain_margin * 0.5 ** (np.asarray(test_ages) / half_life))
    expected = (observed["A_plain_budget_delta_L"]
                + observed["A_budget_delta_L_diff"])
    if abs(check - expected) > 1e-9:
        raise AssertionError(
            "margin-math budget delta %r != library %r"
            % (check, expected))
    auroc_diffs, matched_diffs, budget_diffs = [], [], []
    for _ in range(N_PERM):
        perm_ages = rng.permutation(np.asarray(test_ages))
        wm = plain_margin * 0.5 ** (perm_ages / half_life)
        auroc_diffs.append(auroc_from_margin(wm, wrong) - plain_auroc)
        matched_diffs.append(
            matched_ask(wm, wrong)["delta_L"] - plain_matched)
        perm_cal_ages = rng.permutation(np.asarray(cal_ages))
        budget_diffs.append(budget_delta(
            cal_margin * 0.5 ** (perm_cal_ages / half_life), wm))
    plain_budget = observed["A_plain_budget_delta_L"]
    budget_diffs = [d - plain_budget for d in budget_diffs]

    def summarise(values, obs, favourable):
        arr = np.array(values)
        if favourable == "high":
            frac = float((arr >= obs).mean())
        else:
            frac = float((arr <= obs).mean())
        return {"mean": float(arr.mean()), "sd": float(arr.std()),
                "observed": float(obs),
                "frac_perm_at_least_as_favourable": frac,
                "n_perm": int(len(arr))}

    return {
        "auroc_diff": summarise(
            auroc_diffs, observed["auroc_diff"], "high"),
        "matched_delta_L_diff": summarise(
            matched_diffs, observed["matched_delta_L_diff"], "low"),
        "A_budget_delta_L_diff": summarise(
            budget_diffs, observed["A_budget_delta_L_diff"], "low"),
    }


# -------------------------------------------------------------- analysis
def analyse(name, spec):
    labels, periods, meta = spec["loader"]()
    ref, unit_days = spec["reference"], spec["unit_days"]

    def ages(rows):
        return np.array([(d - ref).total_seconds() / 86400
                         / unit_days for d, _, _ in rows])

    train = periods["train"]
    vocab, idf = build_vocab([t for _, _, t in train])
    X_train = tfidf_matrix([t for _, _, t in train], vocab, idf)
    y_train = np.array([g for _, g, _ in train])
    W, b, fit_info = fit_logistic(X_train, y_train, len(labels))

    scored = {}
    for period, rows in periods.items():
        X = tfidf_matrix([t for _, _, t in rows], vocab, idf)
        probs = predict_probs(X, W, b)
        gold = [g for _, g, _ in rows]
        scored[period] = {"probs": probs, "gold": gold,
                          "ages": ages(rows),
                          "dates": [d for d, _, _ in rows],
                          "cases": probs.tolist()}
    test = scored["test"]
    half_life = 0.5 * float(np.median(test["ages"]))
    half_lives = {"primary": half_life,
                  "half": half_life / 2, "double": half_life * 2}

    period_stats = {}
    for period, s in scored.items():
        margin = margins_of(s["probs"])
        wrong = s["probs"].argmax(axis=1) != np.asarray(s["gold"])
        period_stats[period] = {
            "label": spec["period_labels"][period],
            "n": int(len(s["gold"])),
            "date_min": min(s["dates"]).date().isoformat(),
            "date_max": max(s["dates"]).date().isoformat(),
            "age_min": float(s["ages"].min()) if len(s["ages"]) else None,
            "age_median": float(np.median(s["ages"])),
            "age_max": float(s["ages"].max()),
            "error_rate": float(wrong.mean()),
            "mean_margin": float(margin.mean()),
            "mean_top1": float(s["probs"].max(axis=1).mean()),
            "auroc": auroc_from_margin(margin, wrong),
            "label_counts": {labels[i]: int(c) for i, c in
                             enumerate(collections.Counter(
                                 s["gold"]).get(i, 0)
                                 for i in range(len(labels)))},
        }
    # Test error/margin by calendar year.
    by_year = {}
    margin_test = margins_of(test["probs"])
    wrong_test = (test["probs"].argmax(axis=1)
                  != np.asarray(test["gold"]))
    for year in sorted({d.year for d in test["dates"]}):
        mask = np.array([d.year == year for d in test["dates"]])
        by_year[str(year)] = {
            "n": int(mask.sum()),
            "error_rate": float(wrong_test[mask].mean()),
            "mean_margin": float(margin_test[mask].mean()),
            "mean_age": float(test["ages"][mask].mean())}

    arms = {}
    thresholds_for_boot = {}

    def add_arm(arm_name, cal_period, cal_ages_for_weight,
                hl_key):
        cal = scored[cal_period]
        if hl_key is None:
            cal_cases, test_cases = cal["cases"], test["cases"]
            test_margin = margin_test
        else:
            hl = half_lives[hl_key]
            cal_cases = age_weighted_cases(
                cal["cases"], list(cal_ages_for_weight), hl)
            test_cases = age_weighted_cases(
                test["cases"], list(test["ages"]), hl)
            test_margin = margins_of(np.asarray(test_cases))
        numbers = gate_numbers(cal_cases, cal["gold"],
                               test_cases, test["gold"])
        arms[arm_name] = numbers
        thresholds_for_boot[arm_name] = (
            test_margin, numbers["threshold_budget10"],
            numbers["threshold_cost20"])
        return numbers

    # A: age-labelled calibration (cal_age), hl sensitivities.
    add_arm("A_plain", "cal_age", None, None)
    for hl_key in ("half", "primary", "double"):
        add_arm("A_weighted_" + hl_key, "cal_age",
                scored["cal_age"]["ages"], hl_key)
    # B: fresh calibration, cal ages treated as 0 (fit unweighted).
    add_arm("B_plain", "cal_fresh", None, None)
    add_arm("B_weighted_primary", "cal_fresh",
            np.zeros(len(scored["cal_fresh"]["gold"])), "primary")
    # B-consistent: cal_fresh weighted by its actual ages.
    add_arm("Bconsistent_weighted_primary", "cal_fresh",
            scored["cal_fresh"]["ages"], "primary")
    # Plain gate on cal_fresh is B_plain; rename boot pairing:
    thresholds_for_boot["Bconsistent_plain"] = \
        thresholds_for_boot["B_plain"]

    # Per-age recalibration (extrapolation): quartile bins of
    # cal_age ages, budget threshold per bin, oldest bin applied
    # to all test cases.
    cal_age = scored["cal_age"]
    cal_margin = margins_of(cal_age["probs"])
    cal_wrong = (cal_age["probs"].argmax(axis=1)
                 != np.asarray(cal_age["gold"]))
    edges = np.quantile(cal_age["ages"], [0, .25, .5, .75, 1.0])
    bin_thresholds = []
    for i in range(4):
        if i < 3:
            mask = ((cal_age["ages"] >= edges[i])
                    & (cal_age["ages"] < edges[i + 1]))
        else:
            mask = cal_age["ages"] >= edges[i]
        # Budget threshold: highest cut asking <=10% of the bin
        # (ask = margin < threshold), mirroring Gate's rule.
        sorted_m = np.sort(cal_margin[mask])
        k = int(math.floor(0.10 * mask.sum()))
        thr = float(sorted_m[k]) if k < len(sorted_m) else math.inf
        bin_thresholds.append({
            "age_low": float(edges[i]),
            "age_high": float(edges[i + 1]),
            "n_cal": int(mask.sum()),
            "cal_error_rate": float(cal_wrong[mask].mean()),
            "threshold_budget10": thr,
            "cal_ask_rate": float((cal_margin[mask] < thr).mean())})
    oldest_thr = bin_thresholds[-1]["threshold_budget10"]
    per_age = {
        "bin_thresholds": bin_thresholds,
        "applied_threshold": oldest_thr,
        "note": "all test ages exceed cal_age ages; oldest bin's "
                "threshold applied to every test case "
                "(extrapolation)",
        "delta_L_budget10": delta_l(margin_test < oldest_thr,
                                    wrong_test),
        "ask_rate_budget10": float((margin_test < oldest_thr)
                                   .mean()),
    }

    weighted_test = np.asarray(age_weighted_cases(
        test["cases"], list(test["ages"]), half_life))
    matched = {
        "plain": matched_ask(margin_test, wrong_test),
        "weighted_primary": matched_ask(
            margins_of(weighted_test), wrong_test),
    }
    matched["delta_L_diff_weighted_minus_plain"] = (
        matched["weighted_primary"]["delta_L"]
        - matched["plain"]["delta_L"])
    auroc_plain = auroc_from_margin(margin_test, wrong_test)
    auroc_weighted = auroc_from_margin(
        margins_of(weighted_test), wrong_test)

    boot = bootstrap_diffs(test["probs"], test["gold"],
                           test["ages"], half_life,
                           thresholds_for_boot)
    observed = {
        "auroc_diff": auroc_weighted - auroc_plain,
        "matched_delta_L_diff":
            matched["delta_L_diff_weighted_minus_plain"],
        "A_plain_budget_delta_L":
            arms["A_plain"]["delta_L_budget10"],
        "A_budget_delta_L_diff":
            arms["A_weighted_primary"]["delta_L_budget10"]
            - arms["A_plain"]["delta_L_budget10"],
    }
    perm = permutation_control(
        test["probs"], test["gold"], test["ages"], half_life,
        cal_age["probs"], cal_age["gold"], cal_age["ages"],
        observed)

    # age_report: all post-train labelled cases + test only.
    post = [scored[p] for p in ("cal_fresh", "cal_age", "test")]
    post_cases = [c for s in post for c in s["cases"]]
    post_gold = [g for s in post for g in s["gold"]]
    post_ages = [float(a) for s in post for a in s["ages"]]
    report_all = age_report(post_cases, post_gold, post_ages,
                            bins=spec["age_bins"])
    test_edges = list(np.quantile(
        test["ages"], [0, .25, .5, .75, 1.0]))
    test_edges[0] -= 1e-9
    test_edges[-1] += 1e-9
    report_test = age_report(test["cases"], test["gold"],
                             [float(a) for a in test["ages"]],
                             bins=test_edges)

    k = int(math.ceil(0.10 * len(test["gold"])))
    stale_rows = stale_triage(test["cases"], list(test["ages"]),
                              half_life, limit=k)
    plain_rows = triage(test["cases"],
                        score_type="probabilities", limit=k)

    def top_error(rows):
        return float(np.mean([wrong_test[r["index"]]
                              for r in rows]))

    return {
        "labels": labels, "meta": meta, "unit": spec["unit"],
        "reference_date": ref.date().isoformat(),
        "vocab_size": int(len(vocab)), "fit": fit_info,
        "half_life_primary": half_life,
        "half_lives": half_lives,
        "period_stats": period_stats,
        "test_by_year": by_year,
        "arms": arms,
        "per_age_recalibration": per_age,
        "matched_ask10": matched,
        "auroc_plain": auroc_plain,
        "auroc_weighted_primary": auroc_weighted,
        "auroc_diff": auroc_weighted - auroc_plain,
        "bootstrap": boot,
        "permutation_control": perm,
        "age_report_post_train": report_all,
        "age_report_test_only": report_test,
        "triage_top10": {
            "k": k,
            "stale_triage_error": top_error(stale_rows),
            "plain_triage_error": top_error(plain_rows),
            "test_error_rate": float(wrong_test.mean())},
    }


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return clean(obj.item())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------- report
def fmt(x, digits=3):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    return "%.*f" % (digits, x)


def signed(x, digits=3):
    return "%+.*f" % (digits, x)


def ci_text(entry):
    return "[%s, %s]" % (signed(entry["ci95"][0]),
                         signed(entry["ci95"][1]))


ARM_TITLES = [
    ("A_plain", "A plain (cal_age)"),
    ("A_weighted_half", "A weighted hl/2"),
    ("A_weighted_primary", "A weighted hl (primary)"),
    ("A_weighted_double", "A weighted 2hl"),
    ("B_plain", "B plain (cal_fresh)"),
    ("B_weighted_primary", "B weighted hl (test only)"),
    ("Bconsistent_weighted_primary",
     "B-consistent weighted hl (both sides)"),
]

DATASET_TITLES = {
    "amazon_digital_music": "Amazon Digital Music reviews "
                            "(binary sentiment, primary)",
    "arxiv_abstracts": "arXiv abstracts (primary category, "
                       "primary)",
    "reuters21578": "Reuters-21578 top-8 topics (secondary, "
                    "short horizon)",
}


def write_report(results):
    lines = [
        "# Staleness validation on real time-split data "
        "(2026-12-22)",
        "",
        "Protocol frozen in PROTOCOL.md before the run. Real "
        "timestamps, real drift, frozen classifier trained on an "
        "old period; age = time since the training period ended. "
        "Primary half-life = 0.5 x median test age per dataset "
        "(dates only, mirrors the simulation's hl=30d vs median "
        "age 60d); hl/2 and 2hl are sensitivity. Budget door "
        "(ask_budget=0.10, priced at cost 20) is primary, cost-20 "
        "door secondary. Negative delta_L diff = weighting saves "
        "loss. Bootstrap CIs: %d paired resamples of test cases, "
        "thresholds fixed (calibration noise excluded)."
        % results["n_boot"],
        "",
        "## Headline (weighted hl primary minus plain)",
        "",
        "| dataset | test n / error | AUROC plain -> weighted "
        "(diff, 95% CI) | matched-ask10 dL diff (95% CI) | "
        "A budget dL diff (95% CI), ask plain -> weighted | "
        "perm. frac AUROC / matched |",
        "|---|---|---|---|---|---|",
    ]
    for name, d in results["datasets"].items():
        boot = d["bootstrap"]
        lines.append(
            "| %s | %d / %s | %s -> %s (%s, %s) | %s (%s) | "
            "%s (%s), %s -> %s | %s / %s |"
            % (name, d["period_stats"]["test"]["n"],
               fmt(d["period_stats"]["test"]["error_rate"]),
               fmt(d["auroc_plain"]),
               fmt(d["auroc_weighted_primary"]),
               signed(d["auroc_diff"]),
               ci_text(boot["auroc_weighted_minus_plain"]),
               signed(d["matched_ask10"]
                      ["delta_L_diff_weighted_minus_plain"]),
               ci_text(boot["matched_delta_L_weighted_minus_plain"]),
               signed(d["arms"]["A_weighted_primary"]
                      ["delta_L_budget10"]
                      - d["arms"]["A_plain"]["delta_L_budget10"]),
               ci_text(boot["A_weighted_primary_budget_"
                            "delta_L_diff"]),
               fmt(d["arms"]["A_plain"]["ask_rate_budget10"]),
               fmt(d["arms"]["A_weighted_primary"]
                   ["ask_rate_budget10"]),
               fmt(d["permutation_control"]["auroc_diff"]
                   ["frac_perm_at_least_as_favourable"]),
               fmt(d["permutation_control"]["matched_delta_L_diff"]
                   ["frac_perm_at_least_as_favourable"])))
    am = results["datasets"]["amazon_digital_music"]
    ax = results["datasets"]["arxiv_abstracts"]
    re_ = results["datasets"]["reuters21578"]
    lines += ["",
              "Permutation frac = fraction of %d age permutations "
              "at least as favourable as the observed diff; small "
              "= real age carries error information beyond margin."
              % results["n_perm"], "",
              "## Verdict",
              "",
              "- **Drift between periods is real on both "
              "primaries; age weighting within the test period "
              "does not help on either.** Error rises "
              "cal_fresh -> test (Amazon %s -> %s, arXiv %s -> "
              "%s), but weighted AUROC is worse than plain "
              "(Amazon %s, arXiv %s) and matched-ask10 delta_L "
              "is worse or null (Amazon %s, arXiv %s). "
              "Permutation fractions near 1/2 say the same "
              "thing: within the test window, real age carries "
              "little or no error information beyond margin on "
              "these corpora — the drift is a level shift "
              "between periods (test-by-year error is roughly "
              "flat), and on arXiv the margin already falls "
              "with age. This is the opposite ranking result "
              "from the simulation, where drift was constructed "
              "to rise with each case's age."
              % (fmt(am["period_stats"]["cal_fresh"]
                     ["error_rate"]),
                 fmt(am["period_stats"]["test"]["error_rate"]),
                 fmt(ax["period_stats"]["cal_fresh"]
                     ["error_rate"]),
                 fmt(ax["period_stats"]["test"]["error_rate"]),
                 signed(am["auroc_diff"]), signed(ax["auroc_diff"]),
                 signed(am["matched_ask10"]
                        ["delta_L_diff_weighted_minus_plain"]),
                 signed(ax["matched_ask10"]
                        ["delta_L_diff_weighted_minus_plain"])),
              "- **Budget-door diffs are ask-rate extrapolation, "
              "not ranking gains.** Test ages exceed calibration "
              "ages, so weighted test margins shrink past the "
              "weighted-calibration threshold: Amazon scenario A "
              "collapses to always-ask (ask %s -> %s, delta_L "
              "diff %s) and arXiv asks roughly double (ask %s "
              "-> %s), which prices as a delta_L 'win' only "
              "because asking more at cost-20 pricing is cheap "
              "relative to a %s error rate. B and B-consistent "
              "show the same artefact larger. Sensitivity "
              "half-lives do not rescue ranking: Amazon AUROC "
              "at 2hl is %s (plain %s), arXiv %s (plain %s)."
              % (fmt(am["arms"]["A_plain"]["ask_rate_budget10"]),
                 fmt(am["arms"]["A_weighted_primary"]
                     ["ask_rate_budget10"]),
                 signed(am["arms"]["A_weighted_primary"]
                        ["delta_L_budget10"]
                        - am["arms"]["A_plain"]
                        ["delta_L_budget10"]),
                 fmt(ax["arms"]["A_plain"]["ask_rate_budget10"]),
                 fmt(ax["arms"]["A_weighted_primary"]
                     ["ask_rate_budget10"]),
                 fmt(ax["period_stats"]["test"]["error_rate"]),
                 fmt(am["arms"]["A_weighted_double"]["auroc"]),
                 fmt(am["auroc_plain"]),
                 fmt(ax["arms"]["A_weighted_double"]["auroc"]),
                 fmt(ax["auroc_plain"])),
              "- **Recalibrating the level on recent labelled "
              "data (plain) helps on Amazon, not arXiv.** "
              "A plain (cal_age) vs B plain (cal_fresh) budget "
              "delta_L: Amazon %s vs %s (ask %s vs %s), arXiv "
              "%s vs %s (ask %s vs %s; the fresher calibration "
              "asks more and prices better at cost 20). "
              "Per-age (oldest-bin) "
              "recalibration adds nothing over A plain on "
              "either primary (Amazon %s at ask %s; arXiv %s "
              "at ask %s)."
              % (fmt(am["arms"]["A_plain"]["delta_L_budget10"]),
                 fmt(am["arms"]["B_plain"]["delta_L_budget10"]),
                 fmt(am["arms"]["A_plain"]["ask_rate_budget10"]),
                 fmt(am["arms"]["B_plain"]["ask_rate_budget10"]),
                 fmt(ax["arms"]["A_plain"]["delta_L_budget10"]),
                 fmt(ax["arms"]["B_plain"]["delta_L_budget10"]),
                 fmt(ax["arms"]["A_plain"]["ask_rate_budget10"]),
                 fmt(ax["arms"]["B_plain"]["ask_rate_budget10"]),
                 fmt(am["per_age_recalibration"]
                     ["delta_L_budget10"]),
                 fmt(am["per_age_recalibration"]
                     ["ask_rate_budget10"]),
                 fmt(ax["per_age_recalibration"]
                     ["delta_L_budget10"]),
                 fmt(ax["per_age_recalibration"]
                     ["ask_rate_budget10"])),
              "- **Reuters is uninformative about within-test "
              "age**: its October test stories fall on %s..%s "
              "(age range %s..%s months), so weighted and plain "
              "rankings are near-identical by construction. It "
              "only shows no error rise Mar -> Oct (%s train "
              "in-sample, %s cal_fresh, %s test)."
              % (re_["period_stats"]["test"]["date_min"],
                 re_["period_stats"]["test"]["date_max"],
                 fmt(re_["period_stats"]["test"]["age_min"], 2),
                 fmt(re_["period_stats"]["test"]["age_max"], 2),
                 fmt(re_["period_stats"]["train"]["error_rate"]),
                 fmt(re_["period_stats"]["cal_fresh"]
                     ["error_rate"]),
                 fmt(re_["period_stats"]["test"]["error_rate"])),
              "- Bounds the simulation honestly: age weighting "
              "pays when error rises with each case's own age "
              "inside the deployment window (the simulation's "
              "construction, and the library's motivating "
              "context-age case). Calendar-age drift in these "
              "three corpora does not behave that way at the "
              "pre-chosen half-lives; age_report's between-bin "
              "gradient alone would have suggested weighting "
              "on Amazon (confident-but-stale signature), and "
              "weighting would have hurt. The permutation / "
              "matched-ask check is the part that catches it.",
              ""]

    for name, d in results["datasets"].items():
        unit = d["unit"]
        lines += ["## " + DATASET_TITLES[name], "",
                  "Labels: %s. Reference date %s, age unit %s, "
                  "primary half-life %s %s. Vocab %d, logistic "
                  "fit nit=%d success=%s."
                  % (", ".join(d["labels"]),
                     d["reference_date"], unit,
                     fmt(d["half_life_primary"], 2), unit,
                     d["vocab_size"], d["fit"]["nit"],
                     d["fit"]["success"]), "",
                  "| period | n | dates | age median (range) | "
                  "error | mean margin | AUROC |",
                  "|---|---|---|---|---|---|---|"]
        for period in ("train", "cal_fresh", "cal_age", "test"):
            s = d["period_stats"][period]
            age_text = ("- (training)" if period == "train"
                        else "%s (%s..%s)" % (
                            fmt(s["age_median"], 2),
                            fmt(s["age_min"], 2),
                            fmt(s["age_max"], 2)))
            lines.append(
                "| %s (%s) | %d | %s..%s | %s | %s | %s | %s |"
                % (period, s["label"], s["n"], s["date_min"],
                   s["date_max"], age_text,
                   fmt(s["error_rate"]), fmt(s["mean_margin"]),
                   fmt(s["auroc"])))
        lines += ["", "Test by year: " + "; ".join(
            "%s n=%d err=%s margin=%s" % (
                y, v["n"], fmt(v["error_rate"]),
                fmt(v["mean_margin"]))
            for y, v in d["test_by_year"].items()), "",
                  "| arm | AUROC | dL budget10 | ask budget | "
                  "dL cost20 | ask cost20 |",
                  "|---|---|---|---|---|---|"]
        for arm, title in ARM_TITLES:
            a = d["arms"][arm]
            lines.append(
                "| %s | %s | %s | %s | %s | %s |"
                % (title, fmt(a["auroc"]),
                   fmt(a["delta_L_budget10"]),
                   fmt(a["ask_rate_budget10"]),
                   fmt(a["delta_L_cost20"]),
                   fmt(a["ask_rate_cost20"])))
        boot = d["bootstrap"]
        lines += [
            "",
            "Diffs weighted-primary minus plain, paired bootstrap "
            "95%% CI: AUROC %s %s; matched-ask10 dL %s %s "
            "(plain matched dL %s, weighted %s, asked error "
            "plain %s -> weighted %s); A budget dL %s %s; "
            "A cost20 dL %s %s; B budget dL %s %s (ask %s -> %s: "
            "artefact warning applies); B-consistent budget dL "
            "%s %s (ask %s)."
            % (signed(d["auroc_diff"]),
               ci_text(boot["auroc_weighted_minus_plain"]),
               signed(d["matched_ask10"]
                      ["delta_L_diff_weighted_minus_plain"]),
               ci_text(boot["matched_delta_L_weighted_minus_plain"]),
               fmt(d["matched_ask10"]["plain"]["delta_L"]),
               fmt(d["matched_ask10"]["weighted_primary"]
                   ["delta_L"]),
               fmt(d["matched_ask10"]["plain"]
                   ["asked_error_rate"]),
               fmt(d["matched_ask10"]["weighted_primary"]
                   ["asked_error_rate"]),
               signed(d["arms"]["A_weighted_primary"]
                      ["delta_L_budget10"]
                      - d["arms"]["A_plain"]["delta_L_budget10"]),
               ci_text(boot["A_weighted_primary_budget_"
                            "delta_L_diff"]),
               signed(d["arms"]["A_weighted_primary"]
                      ["delta_L_cost20"]
                      - d["arms"]["A_plain"]["delta_L_cost20"]),
               ci_text(boot["A_weighted_primary_cost20_"
                            "delta_L_diff"]),
               signed(d["arms"]["B_weighted_primary"]
                      ["delta_L_budget10"]
                      - d["arms"]["B_plain"]["delta_L_budget10"]),
               ci_text(boot["B_weighted_primary_budget_"
                            "delta_L_diff"]),
               fmt(d["arms"]["B_plain"]["ask_rate_budget10"]),
               fmt(d["arms"]["B_weighted_primary"]
                   ["ask_rate_budget10"]),
               signed(d["arms"]["Bconsistent_weighted_primary"]
                      ["delta_L_budget10"]
                      - d["arms"]["B_plain"]["delta_L_budget10"]),
               ci_text(boot["Bconsistent_weighted_primary_"
                            "budget_delta_L_diff"]),
               fmt(d["arms"]["Bconsistent_weighted_primary"]
                   ["ask_rate_budget10"])),
            "",
            "Per-age recalibration (oldest cal_age quartile "
            "threshold %s extrapolated to all test): budget dL "
            "%s at ask %s, vs A plain dL %s at ask %s. Cal bin "
            "error/threshold: %s."
            % (fmt(d["per_age_recalibration"]
                   ["applied_threshold"]),
               fmt(d["per_age_recalibration"]["delta_L_budget10"]),
               fmt(d["per_age_recalibration"]
                   ["ask_rate_budget10"]),
               fmt(d["arms"]["A_plain"]["delta_L_budget10"]),
               fmt(d["arms"]["A_plain"]["ask_rate_budget10"]),
               "; ".join(
                   "age %s-%s err %s thr %s" % (
                       fmt(bt["age_low"], 2), fmt(bt["age_high"], 2),
                       fmt(bt["cal_error_rate"]),
                       fmt(bt["threshold_budget10"]))
                   for bt in d["per_age_recalibration"]
                   ["bin_thresholds"])),
            "",
            "Age-permutation control (%d perms): AUROC diff "
            "permuted mean %s (sd %s) vs observed %s, frac >= "
            "observed %s; matched dL diff permuted mean %s "
            "(sd %s) vs observed %s, frac <= observed %s; "
            "A budget dL diff permuted mean %s (sd %s) vs "
            "observed %s, frac <= observed %s."
            % (results["n_perm"],
               signed(d["permutation_control"]["auroc_diff"]
                      ["mean"]),
               fmt(d["permutation_control"]["auroc_diff"]["sd"]),
               signed(d["auroc_diff"]),
               fmt(d["permutation_control"]["auroc_diff"]
                   ["frac_perm_at_least_as_favourable"]),
               signed(d["permutation_control"]
                      ["matched_delta_L_diff"]["mean"]),
               fmt(d["permutation_control"]["matched_delta_L_diff"]
                   ["sd"]),
               signed(d["matched_ask10"]
                      ["delta_L_diff_weighted_minus_plain"]),
               fmt(d["permutation_control"]["matched_delta_L_diff"]
                   ["frac_perm_at_least_as_favourable"]),
               signed(d["permutation_control"]
                      ["A_budget_delta_L_diff"]["mean"]),
               fmt(d["permutation_control"]
                   ["A_budget_delta_L_diff"]["sd"]),
               signed(d["arms"]["A_weighted_primary"]
                      ["delta_L_budget10"]
                      - d["arms"]["A_plain"]["delta_L_budget10"]),
               fmt(d["permutation_control"]
                   ["A_budget_delta_L_diff"]
                   ["frac_perm_at_least_as_favourable"])),
            "",
            "stale_triage top-10%% error %s vs plain triage %s "
            "(test error %s)."
            % (fmt(d["triage_top10"]["stale_triage_error"]),
               fmt(d["triage_top10"]["plain_triage_error"]),
               fmt(d["triage_top10"]["test_error_rate"])),
            "",
            "### age_report, all post-train labelled cases "
            "(age in %s)" % unit,
            "",
            "| age bin | n | error | mean margin | mean top1 | "
            "AUROC | overconf. gap |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in d["age_report_post_train"]["bins"]:
            lines.append(
                "| %s-%s | %d | %s | %s | %s | %s | %s |"
                % (fmt(row["age_low"], 2), fmt(row["age_high"], 2),
                   row["n"], fmt(row["error_rate"]),
                   fmt(row["mean_margin"]), fmt(row["mean_top1"]),
                   fmt(row["auroc"]),
                   fmt(row["overconfidence_gap"])))
        trend = d["age_report_post_train"]["trend"]
        lines += [
            "",
            "Trend youngest->oldest bin: error %s -> %s (%s), "
            "mean margin %s -> %s (%s)."
            % (fmt(trend["error_rate_youngest"]),
               fmt(trend["error_rate_oldest"]),
               signed(trend["error_rate_diff_oldest_minus_youngest"]),
               fmt(trend["mean_margin_youngest"]),
               fmt(trend["mean_margin_oldest"]),
               signed(trend["mean_margin_diff_oldest_minus_youngest"])),
            "",
            "Library suggestion: "
            + " ".join(d["age_report_post_train"]["suggestions"]),
            "",
        ]

    lines += [
        "## Expectations vs outcome (protocol, stated pre-run)",
        "",
    ]
    for name, d in results["datasets"].items():
        ps = d["period_stats"]
        lines.append(
            "- %s: error cal_fresh %s -> cal_age %s -> test %s; "
            "mean margin %s -> %s -> %s. AUROC diff %s; "
            "matched-ask dL diff %s; A budget ask %s -> %s; "
            "B ask %s -> %s, B-consistent ask %s."
            % (name, fmt(ps["cal_fresh"]["error_rate"]),
               fmt(ps["cal_age"]["error_rate"]),
               fmt(ps["test"]["error_rate"]),
               fmt(ps["cal_fresh"]["mean_margin"]),
               fmt(ps["cal_age"]["mean_margin"]),
               fmt(ps["test"]["mean_margin"]),
               signed(d["auroc_diff"]),
               signed(d["matched_ask10"]
                      ["delta_L_diff_weighted_minus_plain"]),
               fmt(d["arms"]["A_plain"]["ask_rate_budget10"]),
               fmt(d["arms"]["A_weighted_primary"]
                   ["ask_rate_budget10"]),
               fmt(d["arms"]["B_plain"]["ask_rate_budget10"]),
               fmt(d["arms"]["B_weighted_primary"]
                   ["ask_rate_budget10"]),
               fmt(d["arms"]["Bconsistent_weighted_primary"]
                   ["ask_rate_budget10"])))
    lines += [
        "",
        "## Reading this honestly",
        "",
        "- Age here is calendar time since training, the "
        "real-data analogue of context age. It bundles every "
        "drift source (vocabulary, label prior where not "
        "balanced away, case mix, difficulty) and cannot "
        "separate them; case-mix confounding is stated in "
        "age_report's caveats and applies to every number above.",
        "- Calibration ages cannot span test ages under calendar "
        "age, so scenario A extrapolates and per-age "
        "recalibration collapses to the oldest-bin threshold. A "
        "deployment whose context age varies within a period "
        "(the library's motivating case) is closer to the "
        "simulation's scenario A than to this design; this run "
        "prices the calendar-age version.",
        "- arXiv classes are balanced by design (no label-prior "
        "drift) and sampled as start/middle/end slices of each "
        "category-year from a current snapshot (primary "
        "categories as listed today). Amazon retains natural "
        "prior drift and drops 3-star reviews. Reuters dates "
        "are a collection artefact with a months-long horizon; "
        "it is a secondary split, not pooled evidence.",
        "- Bootstrap CIs hold thresholds fixed and resample "
        "test cases only; they exclude calibration and "
        "classifier-training uncertainty. Permutation fractions "
        "test age-vs-margin information on these fixed scores, "
        "not drift in general.",
        "- Half-lives were chosen from dates only (0.5 x median "
        "test age). A half-life fitted on cal_age would be a "
        "different, post-hoc analysis and is not reported as "
        "validation.",
        "",
    ]
    with open(os.path.join(HERE, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines))


def main():
    results = {
        "kind": "real time-split validation (observed ages and "
                "drift; permutation control only is simulated)",
        "protocol": "PROTOCOL.md frozen 2026-12-22 before run",
        "n_boot": N_BOOT, "n_perm": N_PERM,
        "seed_boot": SEED_BOOT, "seed_perm": SEED_PERM,
        "classifier": "multinomial logistic on sublinear "
                      "TF-IDF (df>=5, vocab cap 12000), "
                      "sum NLL + 0.5||W||^2, L-BFGS-B, "
                      "numpy/scipy, no sklearn",
        "datasets": {},
    }
    for name, spec in DATASETS.items():
        print("== %s" % name, flush=True)
        results["datasets"][name] = analyse(name, spec)
        d = results["datasets"][name]
        print("%s: test err %.3f AUROC %.3f->%.3f matched dL "
              "diff %+.3f A budget dL diff %+.3f ask %.3f->%.3f"
              % (name, d["period_stats"]["test"]["error_rate"],
                 d["auroc_plain"], d["auroc_weighted_primary"],
                 d["matched_ask10"]
                 ["delta_L_diff_weighted_minus_plain"],
                 d["arms"]["A_weighted_primary"]["delta_L_budget10"]
                 - d["arms"]["A_plain"]["delta_L_budget10"],
                 d["arms"]["A_plain"]["ask_rate_budget10"],
                 d["arms"]["A_weighted_primary"]
                 ["ask_rate_budget10"]), flush=True)
    results = clean(results)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    write_report(results)
    print("wrote results.json and REPORT.md")


if __name__ == "__main__":
    main()
