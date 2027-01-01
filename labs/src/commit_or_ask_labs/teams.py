"""Priced decision layer for research-team pipelines.

Field study 2 (2026-12-30, ``experiments/repo-field-study2-2026-12-30/``)
found the same shape in agent labs, inspection, materials screening,
annotation and HIL robotics: scores exist in-frame, thresholds are
constants, human help is unpriced, and ask-rate versus error avoided
is reported nowhere. This module prices those decisions around the
pipeline the team already runs. It trains nothing, plans nothing and
platforms nothing: acquisition, query strategies, conformal sets and
deferral training stay with their owners.

Every function takes plain dict rows (the log shape teams already
have) and returns plain dicts. Prices are always the caller's: no
cost is invented here, because a default scrap/escape/minute price
would be a claim about someone else's line. Every price parameter
is required (no silent defaults, and no illustrative_prices form:
there is no honest illustrative scrap or escape price), and each
result echoes the prices it was computed at under ``prices`` so a
report can be read without hunting the call site. The non-price
assumptions -- review_reliability, uplift and the materials
test_reliability -- have no silent perfect defaults either:
each defaults to None and omitting it raises, unless
illustrative_prices=True fills 1.0 as an explicitly
illustrative assumption, labelled ``prices_assumed`` in every
output that uses it. Declaring 1.0 explicitly is the caller's
own perfect-review / always-saves / perfect-test claim, echoed
back as declared, not assumed.

Ask loss models: inspection = residual expected commit loss (review_reliability); QueuePolicy = covered fraction; intervention = uplift fraction; materials test = test_cost plus (1 - test_reliability) x cheaper commit/reject loss. Unified table: docs/reliability.md.
"""

import csv
import json
import math
import random
from pathlib import Path

from commit_or_ask._core import (_bootstrap_mean_ci, _price_label,
                    _resolve_prices, _validate_n_boot)

TEAMS_CAVEAT = (
    "Expected losses are only as good as the probabilities and "
    "prices fed in. p_defect / p_pass / p_failure must be "
    "calibrated probabilities, not raw scores; run the audit or "
    "discrimination check first when unsure. Human reliability "
    "and intervention uplift are caller-stated assumptions, "
    "reported back in every result, never measured here."
)


def _finite(name, value, minimum=None, maximum=None):
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite, got %r" % (name, value))
    if minimum is not None and out < minimum:
        raise ValueError("%s must be >= %s, got %s" % (name, minimum, out))
    if maximum is not None and out > maximum:
        raise ValueError("%s must be <= %s, got %s" % (name, maximum, out))
    return out


def _prob(name, value):
    return _finite(name, value, 0.0, 1.0)


def _resolve_assumption(name, value, illustrative_prices, door):
    """(value, prices_assumed) for a reliability/uplift input.

    No silent perfect human/test/intervention: None raises
    unless illustrative_prices=True fills 1.0, reported in
    prices_assumed so every output labels it assumed, not the
    caller's. An explicit value is validated in [0, 1] and
    assumed is empty."""
    values, assumed = _resolve_prices(
        {name: (value, 1.0)}, illustrative_prices, door)
    return _prob(name, values[name]), assumed


def _assumed_label(assumed):
    """Human label for assumed illustrative values, or None."""
    if not assumed:
        return None
    prices = _price_label(assumed)["prices_assumed"]
    return ("illustrative prices assumed (not your prices): "
            + ", ".join("%s=%g" % kv
                        for kv in prices.items()))


def _label_fields(assumed):
    return {"prices_assumed": dict(assumed),
            "illustrative_prices": bool(assumed),
            "price_label": _assumed_label(assumed)}


def _rows(rows, name="rows"):
    rows = list(rows)
    if not rows:
        raise ValueError("%s must not be empty" % name)
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("%s[%d] must be a dict, got %r"
                             % (name, i, type(row).__name__))
    return rows


def _first(row, keys, default=None):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return None

    def ranks(values):
        order = sorted(range(n), key=lambda i: values[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else None


# ------------------------------------------------------------------
# Ask-rate metric (agent labs: clarification / approval is an ask)
# ------------------------------------------------------------------

def ask_rate_report(decisions, ask_actions=("ask", "review",
                                            "escalate", "intervene",
                                            "test"),
                    gold_key="correct"):
    """Ask-rate versus error avoided, the unreported metric.

    ``decisions`` is a sequence of dicts with an ``action`` key
    (``commit``/``ask``/... as produced by any gate in this library
    or by an Inspect-style approver recipe) and optionally a
    ``correct`` boolean for what committing would have done.
    Returns counts and rates per action, the ask rate, and -- when
    gold is present -- errors avoided per 100 *labelled* asks
    (wrong commits the labelled asks intercepted, divided by
    labelled asks; ``gold_coverage`` says how much of the log
    that extrapolation rests on). Without gold that field is
    ``None``, never estimated. ``approve``/``commit``/``pass``
    count as commits, ``reject`` as a commit-side action; pass
    ``ask_actions`` to override for your vocabulary.
    """
    decisions = _rows(decisions, "decisions")
    ask_actions = tuple(ask_actions)
    counts = {}
    n_ask = n_wrong_asked = n_gold_asked = 0
    n_wrong_committed = n_gold_committed = 0
    for row in decisions:
        action = row.get("action")
        if action is None:
            raise ValueError("each decision needs an 'action' key")
        counts[action] = counts.get(action, 0) + 1
        correct = row.get(gold_key)
        if action in ask_actions:
            n_ask += 1
            if correct is not None:
                n_gold_asked += 1
                n_wrong_asked += 0 if correct else 1
        else:
            if correct is not None:
                n_gold_committed += 1
                n_wrong_committed += 0 if correct else 1
    n = len(decisions)
    return {
        "n": n,
        "counts": counts,
        "rates": {a: c / n for a, c in sorted(counts.items())},
        "ask_rate": n_ask / n,
        "asks_per_100": 100.0 * n_ask / n,
        "errors_avoided_per_100_labelled_asks": (
            100.0 * n_wrong_asked / n_gold_asked
            if n_gold_asked else None),
        "n_labelled_asks": n_gold_asked,
        "wrong_commit_rate": (
            n_wrong_committed / n_gold_committed
            if n_gold_committed else None),
        "gold_coverage": (n_gold_asked + n_gold_committed) / n,
        "caveat": TEAMS_CAVEAT,
    }


# ------------------------------------------------------------------
# Inspection: PASS / REVIEW / REJECT priced three ways
# ------------------------------------------------------------------

INSPECTION_ACTIONS = ("pass", "review", "reject")


def _inspection_prices(row, scrap_cost, escape_cost, review_minutes,
                       inspector_minute_cost, category_costs):
    category = row.get("category")
    overrides = (category_costs or {}).get(category, {})
    scrap = _finite("scrap_cost",
                    overrides.get("scrap_cost", scrap_cost), 0.0)
    escape = _finite("escape_cost",
                     overrides.get("escape_cost", escape_cost), 0.0)
    minutes = _finite("review_minutes",
                      _first(row, ("review_minutes",),
                             overrides.get("review_minutes",
                                           review_minutes)), 0.0)
    minute_cost = _finite(
        "inspector_minute_cost",
        overrides.get("inspector_minute_cost",
                      inspector_minute_cost), 0.0)
    return scrap, escape, minutes, minute_cost


def inspection_band(scrap_cost, escape_cost, review_minutes,
                    inspector_minute_cost, review_reliability=None,
                    illustrative_prices=False):
    """The p_defect band where REVIEW is the cheapest action.

    Solves the three expected-loss lines. Returns the pass/review
    and review/reject crossings (clipped to [0, 1]) and whether a
    review band exists at all at these prices: when inspector time
    is expensive relative to scrap and escape, the honest answer
    is a two-way pass/reject cut, and ``band_exists`` says so
    instead of forcing a review tier. review_reliability
    has no silent perfect default: declare it, or
    illustrative_prices=True fills 1.0 labelled
    ``prices_assumed`` in the output.
    """
    scrap = _finite("scrap_cost", scrap_cost, 0.0)
    escape = _finite("escape_cost", escape_cost, 0.0)
    review = (_finite("review_minutes", review_minutes, 0.0)
              * _finite("inspector_minute_cost",
                        inspector_minute_cost, 0.0))
    rel, assumed = _resolve_assumption(
        "review_reliability", review_reliability,
        illustrative_prices, "teams inspection_band")
    # E_pass = p*escape ; E_reject = (1-p)*scrap
    # E_review = review + (1-rel)*(p*escape + (1-p)*scrap)
    # pass/review crossing: p*escape = review + (1-rel)*(...)
    #   p*(rel*escape + (1-rel)*scrap) = review + (1-rel)*scrap
    den_lo = rel * escape + (1 - rel) * scrap
    lo = ((review + (1 - rel) * scrap) / den_lo
          if den_lo > 0 else 1.0)
    # review/reject crossing:
    #   (1-p)*scrap = review + (1-rel)*(p*escape + (1-p)*scrap)
    #   (1-p)*rel*scrap - p*(1-rel)*escape = review
    den_hi = rel * scrap + (1 - rel) * escape
    hi = ((rel * scrap - review) / den_hi if den_hi > 0 else 0.0)
    two_way = (scrap / (scrap + escape)
               if scrap + escape > 0 else 0.5)
    band_exists = lo < hi and lo < 1.0 and hi > 0.0
    return {
        # No band: both crossings collapse to the two-way cut, so
        # applying them directly still yields a sane pass/reject
        # rule instead of inverted thresholds.
        "pass_below": (min(max(lo, 0.0), 1.0) if band_exists
                       else two_way),
        "reject_above": (min(max(hi, 0.0), 1.0) if band_exists
                         else two_way),
        "band_exists": band_exists,
        "two_way_cut": two_way,
        "review_cost": review,
        "review_reliability": rel,
        "prices": {"scrap_cost": scrap, "escape_cost": escape,
                   "review_minutes": _finite(
                       "review_minutes", review_minutes, 0.0),
                   "inspector_minute_cost": _finite(
                       "inspector_minute_cost",
                       inspector_minute_cost, 0.0),
                   "review_reliability": rel},
        **_label_fields(assumed),
        "caveat": TEAMS_CAVEAT,
    }


def inspection_decisions(rows, scrap_cost, escape_cost,
                         review_minutes, inspector_minute_cost,
                         category_costs=None, review_reliability=None,
                         capacity_minutes=None,
                         illustrative_prices=False):
    """PASS / REVIEW / REJECT per part, priced scrap vs escape
    vs inspector minute, with optional per-category prices.

    Each row needs ``p_defect`` (calibrated probability the part
    is defective; ``score`` is accepted as an alias and then the
    calibration burden is yours, stated in the caveat) and may
    carry ``id``, ``category`` and its own ``review_minutes``.
    ``category_costs`` maps category -> dict overriding any of
    scrap_cost / escape_cost / review_minutes /
    inspector_minute_cost, because a cosmetic scratch and a
    structural crack do not share prices.

    ``capacity_minutes`` is the human-time cap: if priced reviews
    exceed it, reviews are kept by expected saving per inspector
    minute and the rest fall back to their cheaper commit action,
    flagged ``capacity_downgraded``. The cap binds visibly, never
    silently. review_reliability has no silent perfect
    default: declare it, or illustrative_prices=True fills
    1.0 labelled ``prices_assumed`` on the result and on
    every decision.
    """
    rows = _rows(rows)
    rel, assumed = _resolve_assumption(
        "review_reliability", review_reliability,
        illustrative_prices, "teams inspection_decisions")
    if capacity_minutes is not None:
        capacity_minutes = _finite("capacity_minutes",
                                   capacity_minutes, 0.0)
    out = []
    for i, row in enumerate(rows):
        p_raw = _first(row, ("p_defect", "score", "p"))
        if p_raw is None:
            raise ValueError("rows[%d] needs p_defect" % i)
        p = _prob("p_defect", p_raw)
        scrap, escape, minutes, minute_cost = _inspection_prices(
            row, scrap_cost, escape_cost, review_minutes,
            inspector_minute_cost, category_costs)
        losses = {
            "pass": p * escape,
            "reject": (1 - p) * scrap,
            "review": (minutes * minute_cost
                       + (1 - rel) * (p * escape
                                      + (1 - p) * scrap)),
        }
        # Ties go to commit actions: never spend inspector
        # minutes for zero saving.
        action = min(("pass", "reject", "review"),
                     key=lambda a: losses[a])
        commit_action = ("pass" if losses["pass"] <= losses["reject"]
                         else "reject")
        out.append({
            "id": row.get("id", i),
            "category": row.get("category"),
            "p_defect": p,
            "action": action,
            "expected_losses": losses,
            "expected_loss": losses[action],
            "review_minutes": minutes,
            "saving_per_minute": (
                (losses[commit_action] - losses["review"]) / minutes
                if action == "review" and minutes > 0 else None),
            "capacity_downgraded": False,
            "review_reliability": rel,
            "prices": {"scrap_cost": scrap,
                       "escape_cost": escape,
                       "review_minutes": minutes,
                       "inspector_minute_cost": minute_cost,
                       "review_reliability": rel},
            **_label_fields(assumed),
            "_commit_action": commit_action,
            "_gold": _first(row, ("defect", "gold", "is_defect")),
        })
    total_review_minutes = sum(d["review_minutes"] for d in out
                               if d["action"] == "review")
    if (capacity_minutes is not None
            and total_review_minutes > capacity_minutes):
        reviews = [d for d in out if d["action"] == "review"]
        reviews.sort(
            key=lambda d: -(d["saving_per_minute"]
                            if d["saving_per_minute"] is not None
                            else float("inf")))
        kept = 0.0
        for d in reviews:
            if kept + d["review_minutes"] <= capacity_minutes:
                kept += d["review_minutes"]
            else:
                d["action"] = d["_commit_action"]
                d["expected_loss"] = d["expected_losses"][d["action"]]
                d["capacity_downgraded"] = True
        total_review_minutes = kept
    for d in out:
        del d["_commit_action"]
    return {
        "decisions": out,
        "counts": {a: sum(1 for d in out if d["action"] == a)
                   for a in INSPECTION_ACTIONS},
        "review_minutes_total": total_review_minutes,
        "capacity_minutes": capacity_minutes,
        "n_capacity_downgraded": sum(
            1 for d in out if d["capacity_downgraded"]),
        "expected_loss_total": sum(d["expected_loss"] for d in out),
        "review_reliability": rel,
        "prices": {"scrap_cost": _finite("scrap_cost", scrap_cost,
                                         0.0),
                   "escape_cost": _finite("escape_cost",
                                          escape_cost, 0.0),
                   "review_minutes": _finite(
                       "review_minutes", review_minutes, 0.0),
                   "inspector_minute_cost": _finite(
                       "inspector_minute_cost",
                       inspector_minute_cost, 0.0),
                   "review_reliability": rel,
                   "category_costs": category_costs},
        **_label_fields(assumed),
        "caveat": TEAMS_CAVEAT,
    }


def evaluate_inspection(rows, scrap_cost, escape_cost, review_minutes,
                        inspector_minute_cost, category_costs=None,
                        review_reliability=None, capacity_minutes=None,
                        incumbent=(0.5, 0.5), n_boot=1000, seed=0,
                        illustrative_prices=False):
    """Realised loss of the priced band vs the incumbent band.

    Rows need ``p_defect`` and ``defect`` (bool). ``incumbent`` is
    the (pass_below, reject_above) pair the line runs today --
    (0.5, 0.5) is the symmetric F1-style cut Anomalib-style
    defaults amount to. Review realised loss charges inspector
    minutes plus, with probability ``1 - review_reliability`` in
    expectation, the commit error the inspector would have made;
    that expectation is labelled, not hidden in a coin flip.
    Paired bootstrap CI on priced-minus-incumbent loss.
    review_reliability has no silent perfect default:
    declare it, or illustrative_prices=True fills 1.0
    labelled ``prices_assumed`` in the output.
    """
    rows = _rows(rows)
    rel, assumed = _resolve_assumption(
        "review_reliability", review_reliability,
        illustrative_prices, "teams evaluate_inspection")
    lo, hi = incumbent
    lo = _prob("incumbent pass_below", lo)
    hi = _prob("incumbent reject_above", hi)
    if lo > hi:
        raise ValueError("incumbent pass_below must be <= reject_above")
    priced = inspection_decisions(
        rows, scrap_cost, escape_cost, review_minutes,
        inspector_minute_cost, category_costs=category_costs,
        review_reliability=rel, capacity_minutes=capacity_minutes)

    def realised(row, action):
        defect = _first(row, ("defect", "gold", "is_defect"))
        if defect is None:
            raise ValueError("evaluate_inspection rows need defect")
        scrap, escape, minutes, minute_cost = _inspection_prices(
            row, scrap_cost, escape_cost, review_minutes,
            inspector_minute_cost, category_costs)
        if action == "pass":
            return escape if defect else 0.0
        if action == "reject":
            return 0.0 if defect else scrap
        wrong = escape if defect else scrap
        return minutes * minute_cost + (1 - rel) * wrong

    deltas = []
    totals = {"priced": 0.0, "incumbent": 0.0, "always_pass": 0.0,
              "always_reject": 0.0, "always_review": 0.0}
    for row, decision in zip(rows, priced["decisions"]):
        p = decision["p_defect"]
        inc_action = ("pass" if p < lo else
                      "reject" if p > hi else "review")
        losses = {
            "priced": realised(row, decision["action"]),
            "incumbent": realised(row, inc_action),
            "always_pass": realised(row, "pass"),
            "always_reject": realised(row, "reject"),
            "always_review": realised(row, "review"),
        }
        for key, value in losses.items():
            totals[key] += value
        deltas.append(losses["priced"] - losses["incumbent"])
    n = len(rows)
    # Shared-core paired bootstrap (aggregated at large n;
    # seeded endpoints may move within Monte Carlo error vs
    # the old per-draw loop, point estimates never do).
    _ci = _bootstrap_mean_ci(deltas, _validate_n_boot(n_boot),
                             seed)
    ci = list(_ci) if _ci is not None else None
    return {
        "n": n,
        "loss_per_part": {k: v / n for k, v in totals.items()},
        "priced_minus_incumbent": sum(deltas) / n,
        "priced_minus_incumbent_ci": ci,
        "counts": priced["counts"],
        "review_minutes_total": priced["review_minutes_total"],
        "n_capacity_downgraded": priced["n_capacity_downgraded"],
        "incumbent": [lo, hi],
        "review_reliability": rel,
        "prices": priced["prices"],
        **_label_fields(assumed),
        "caveat": TEAMS_CAVEAT,
    }


# ------------------------------------------------------------------
# Materials: pred + sigma -> commit / test / reject
# ------------------------------------------------------------------

def from_pred_sigma(rows, tau, direction="above"):
    """Pool-screening rows (pred, sigma) -> priced candidates.

    Accepts dict rows with ``pred``/``mean`` and ``sigma``/``sd``
    (CrabNet/MODNet DataFrame shape via ``to_dict("records")``),
    or a DataFrame-like object with ``to_dict``. ``tau`` is the
    pass bar on the property; ``direction="above"`` means pass is
    pred >= tau (strength), ``"below"`` pass is pred <= tau
    (energy above hull). Returns rows enriched with ``p_pass``
    under a normal predictive -- an assumption, stated, and
    checkable with :func:`sigma_validity_check` when outcomes
    exist. Sigma must be positive; a zero sigma is a claim of
    certainty and is refused rather than priced.
    """
    if hasattr(rows, "to_dict"):
        try:
            rows = rows.to_dict("records")
        except Exception:
            pass
    rows = _rows(rows)
    tau = _finite("tau", tau)
    if direction not in ("above", "below"):
        raise ValueError("direction must be 'above' or 'below'")
    out = []
    for i, row in enumerate(rows):
        pred = _first(row, ("pred", "mean", "mu", "prediction"))
        sigma = _first(row, ("sigma", "sd", "std", "uncertainty"))
        if pred is None or sigma is None:
            raise ValueError("rows[%d] needs pred and sigma" % i)
        pred = _finite("pred", pred)
        sigma = _finite("sigma", sigma)
        if sigma <= 0:
            raise ValueError(
                "rows[%d] sigma must be > 0; zero sigma claims "
                "certainty and cannot be priced" % i)
        z = (pred - tau) / sigma
        p_pass = _phi(z) if direction == "above" else _phi(-z)
        enriched = dict(row)
        enriched.update({"id": row.get("id", i), "pred": pred,
                         "sigma": sigma, "p_pass": p_pass,
                         "tau": tau, "direction": direction})
        out.append(enriched)
    return out


def sigma_validity_check(rows, tau, direction="above", n_bins=5,
                         min_auroc=0.55, max_ece=0.10):
    """Does sigma earn its place? Calibration of p_pass vs truth.

    Rows need pred, sigma and ``outcome`` (measured property) or
    ``passed`` (bool). Reports AUROC of p_pass for passing,
    expected calibration error over bins, and Spearman(sigma,
    |error|) when outcomes are numeric. Verdict ``earned`` needs
    AUROC >= 0.55, ECE <= 0.10 and both classes present;
    otherwise ``abstain`` -- price from pred alone or collect
    outcomes, do not let an uninformative or overconfident
    sigma widen the test band. The verdict judges p_pass, which
    is what pricing consumes.
    """
    if int(n_bins) != n_bins or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    enriched = from_pred_sigma(rows, tau, direction=direction)
    labelled = []
    for row in enriched:
        passed = row.get("passed")
        outcome = row.get("outcome")
        if passed is None and outcome is not None:
            outcome = _finite("outcome", outcome)
            passed = (outcome >= tau if direction == "above"
                      else outcome <= tau)
        if passed is not None:
            labelled.append((row, bool(passed), outcome))
    if len(labelled) < 10:
        return {"verdict": "abstain", "n_labelled": len(labelled),
                "n_pass": sum(1 for _, p, _ in labelled if p),
                "n_fail": sum(1 for _, p, _ in labelled if not p),
                "auroc_p_pass": None, "ece": None,
                "spearman_sigma_abs_error": None,
                "reason": "fewer than 10 labelled outcomes; sigma "
                          "validity unmeasured",
                "caveat": TEAMS_CAVEAT}
    pos = [r["p_pass"] for r, p, _ in labelled if p]
    neg = [r["p_pass"] for r, p, _ in labelled if not p]
    auroc_value = None
    if pos and neg:
        wins = sum(1.0 if a > b else 0.5 if a == b else 0.0
                   for a in pos for b in neg)
        auroc_value = wins / (len(pos) * len(neg))
    bins = {}
    for row, passed, _ in labelled:
        b = min(n_bins - 1, int(row["p_pass"] * n_bins))
        bins.setdefault(b, []).append((row["p_pass"], passed))
    ece = 0.0
    for members in bins.values():
        mean_p = sum(m[0] for m in members) / len(members)
        frac = sum(1 for m in members if m[1]) / len(members)
        ece += len(members) / len(labelled) * abs(mean_p - frac)
    spearman_sigma = None
    numeric = [(r["sigma"], abs(r["pred"] - o))
               for r, _, o in labelled if o is not None]
    if len(numeric) >= 10:
        spearman_sigma = _spearman([x for x, _ in numeric],
                                   [y for _, y in numeric])
    from commit_or_ask.spine import EarnedBar
    bar = EarnedBar("auroc", min_auroc, min_each=0,
                    max_ece=max_ece)
    earned = bar.verdict(auroc_value, ece=ece)["verdict"] \
        == "earned" 
    return {
        "verdict": "earned" if earned else "abstain",
        "bar": bar.verdict(auroc_value, ece=ece)["bar"],
        "n_labelled": len(labelled),
        "n_pass": len(pos), "n_fail": len(neg),
        "auroc_p_pass": auroc_value,
        "ece": ece,
        "spearman_sigma_abs_error": spearman_sigma,
        "reason": (None if earned else
                   "p_pass does not earn a test band (AUROC %s, "
                   "ECE %.3f; need AUROC >= 0.55 and ECE <= 0.10) "
                   "-- recalibrate sigma or price from pred alone"
                   % ("unmeasured" if auroc_value is None
                      else "%.3f" % auroc_value, ece)),
        "caveat": TEAMS_CAVEAT,
    }


def materials_decisions(rows, tau, false_commit_cost, missed_cost,
                        test_cost, direction="above",
                        test_budget=None, test_reliability=None,
                        illustrative_prices=False):
    """Commit / test / reject per candidate, priced.

    Commit loss is (1-p_pass)*false_commit_cost (synthesise or
    ship a dud), reject loss is p_pass*missed_cost (walk past a
    winner), test loss is test_cost + (1 - test_reliability)
    x the cheaper commit/reject loss: the test resolves
    pass/fail with probability test_reliability, and the
    unresolved fraction falls back to the prior decision.
    test_reliability has no silent perfect-test default:
    declare it (1.0 declares a validation assay that reveals
    pass/fail exactly; for a noisy measurement with a stated
    sd use screening.value_of_test instead), or
    illustrative_prices=True fills 1.0 labelled
    ``prices_assumed`` in the output. This is the stop/commit
    gate around a planner, not another acquisition function.
    ``test_budget`` caps the number of tests, kept by expected
    saving; the rest fall back to commit/reject flagged.
    """
    enriched = from_pred_sigma(rows, tau, direction=direction)
    false_commit = _finite("false_commit_cost", false_commit_cost, 0.0)
    missed = _finite("missed_cost", missed_cost, 0.0)
    test = _finite("test_cost", test_cost, 0.0)
    rel, assumed = _resolve_assumption(
        "test_reliability", test_reliability,
        illustrative_prices, "teams materials_decisions")
    out = []
    for row in enriched:
        p = row["p_pass"]
        losses = {"commit": (1 - p) * false_commit,
                  "reject": p * missed}
        losses["test"] = (test + (1 - rel)
                          * min(losses.values()))
        action = min(losses, key=lambda a: losses[a])
        commit_action = ("commit" if losses["commit"]
                         <= losses["reject"] else "reject")
        out.append({
            "id": row["id"], "pred": row["pred"],
            "sigma": row["sigma"], "p_pass": p,
            "action": action, "expected_losses": losses,
            "expected_loss": losses[action],
            "saving_vs_best_commit": (losses[commit_action]
                                     - losses["test"]),
            "test_reliability": rel,
            **_label_fields(assumed),
            "budget_downgraded": False,
            "_commit_action": commit_action,
        })
    if test_budget is not None:
        if int(test_budget) != test_budget or test_budget < 0:
            raise ValueError("test_budget must be a non-negative "
                             "integer count of tests")
        test_budget = int(test_budget)
        tests = [d for d in out if d["action"] == "test"]
        if len(tests) > test_budget:
            tests.sort(key=lambda d: -d["saving_vs_best_commit"])
            for d in tests[test_budget:]:
                d["action"] = d["_commit_action"]
                d["expected_loss"] = d["expected_losses"][d["action"]]
                d["budget_downgraded"] = True
    for d in out:
        del d["_commit_action"]
    return {
        "decisions": out,
        "counts": {a: sum(1 for d in out if d["action"] == a)
                   for a in ("commit", "test", "reject")},
        "expected_loss_total": sum(d["expected_loss"] for d in out),
        "test_reliability": rel,
        "prices": {"false_commit_cost": false_commit,
                   "missed_cost": missed,
                   "test_cost": test,
                   "test_reliability": rel},
        **_label_fields(assumed),
        "test_assumption": (
            "test resolves pass/fail at test_reliability=%g "
            "(declared, or labelled illustrative in "
            "prices_assumed); the unresolved fraction "
            "falls back to the cheaper commit/reject "
            "expected loss; a noisy measurement with a "
            "stated sd belongs in screening" % rel),
        "caveat": TEAMS_CAVEAT,
    }


# ------------------------------------------------------------------
# Embeddable queue policy + human-time caps (annotation / review)
# ------------------------------------------------------------------

class QueuePolicy:
    """A priced policy to sit in front of an existing queue.

    Not a platform and not a query strategy: given rows with
    ``expected_loss`` (or ``p_error`` x ``error_cost``) and
    ``review_minutes``, it spends a human-time budget where
    expected loss avoided per reviewer minute is highest, while
    reserving ``audit_share`` of the minutes for a random audit
    slice kept separate from active labels -- auditing only what
    the model flagged teaches you about suspicion, not about the
    population. Deterministic given ``seed``.
    review_reliability has no silent perfect default: declare
    it, or illustrative_prices=True fills 1.0 labelled
    ``prices_assumed`` in every select() output.
    """

    def __init__(self, budget_minutes, audit_share=0.1, seed=0,
                 review_reliability=None,
                 illustrative_prices=False):
        self.budget_minutes = _finite("budget_minutes",
                                      budget_minutes, 0.0)
        self.audit_share = _prob("audit_share", audit_share)
        self.seed = seed
        # No silent perfect reviewer: declare
        # review_reliability, or illustrative_prices=True
        # fills 1.0 labelled prices_assumed in select().
        (self.review_reliability,
         self.prices_assumed) = _resolve_assumption(
            "review_reliability", review_reliability,
            illustrative_prices, "teams QueuePolicy")
        self.illustrative_prices = bool(self.prices_assumed)

    def select(self, rows):
        """Select via the one spine queue (expected loss per
        reviewer minute, random-prefix audit slice reserved);
        output shape unchanged from the teams door."""
        from commit_or_ask.spine import review_queue as _spine_queue
        rows = _rows(rows)
        prepared = []
        for i, row in enumerate(rows):
            minutes_raw = _first(row, ("review_minutes", "minutes"))
            if minutes_raw is None:
                raise ValueError("rows[%d] needs review_minutes; "
                                 "minute consumption is not "
                                 "invented here" % i)
            minutes = _finite("review_minutes", minutes_raw, 0.0)
            if minutes <= 0:
                raise ValueError("rows[%d] review_minutes must "
                                 "be > 0" % i)
            expected = row.get("expected_loss")
            if expected is None:
                p_error = _first(row, ("p_error", "p_wrong"))
                error_cost = row.get("error_cost")
                if p_error is None or error_cost is None:
                    raise ValueError(
                        "rows[%d] needs expected_loss or "
                        "p_error + error_cost" % i)
                expected = (_prob("p_error", p_error)
                            * _finite("error_cost", error_cost, 0.0))
            expected = _finite("expected_loss", expected, 0.0)
            prepared.append({
                "id": row.get("id", i),
                "expected_loss": expected,
                "review_minutes": minutes,
                # Gross coverage: reviewer time is the budget
                # constraint here, not a per-ask price.
                "ask_cost": 0.0,
                "kind": row.get("kind", "active"),
            })
        result = _spine_queue(
            prepared, capacity_minutes=self.budget_minutes,
            audit_share=self.audit_share, seed=self.seed,
            review_reliability=self.review_reliability,
            return_unused_audit=False)
        original_kind = {r["id"]: r["kind"] for r in prepared}
        active, audit = [], []
        for row in result["queue"]:
            item = {
                "id": row["id"],
                "expected_loss": row["expected_loss"],
                "review_minutes": row["review_minutes"],
                "loss_per_minute": (row["expected_loss"]
                                    / row["review_minutes"]),
                "kind": original_kind.get(row["id"],
                                          row["kind"]),
                "selection": row["kind"],
            }
            (audit if row["kind"] == "audit" else active).append(item)
        selected_ids = {r["id"] for r in active + audit}
        deferred = [r["id"] for r in prepared
                    if r["id"] not in selected_ids]
        return {
            "active": active,
            "audit": audit,
            "deferred_ids": deferred,
            "minutes_used": result["minutes_used"],
            "budget_minutes": self.budget_minutes,
            "audit_minutes": sum(r["review_minutes"]
                                 for r in audit),
            "expected_loss_covered_active": (
                self.review_reliability * sum(
                    a["expected_loss"] for a in active)),
            "review_reliability": self.review_reliability,
            "prices": {"budget_minutes": self.budget_minutes,
                       "audit_share": self.audit_share,
                       "review_reliability":
                           self.review_reliability},
            **_label_fields(self.prices_assumed),
            "selection": "greedy by expected loss per minute; "
                         "not knapsack-optimal",
            "caveat": TEAMS_CAVEAT,
        }


# ------------------------------------------------------------------
# Intervention-minute budgeting (HIL robotics)
# ------------------------------------------------------------------

def intervention_budget(rows, minute_budget, minute_cost,
                        failure_cost, uplift=None,
                        illustrative_prices=False):
    """Which episodes earn scarce human intervention minutes?

    Each row: ``p_failure`` (calibrated), ``intervention_minutes``,
    optionally per-row ``failure_cost`` / ``uplift`` (fraction of
    failures intervention prevents; 1.0 = intervention always
    saves the episode). uplift has no silent always-saves
    default: declare it (per row or as the base ``uplift``),
    or illustrative_prices=True fills 1.0 for rows with no
    declared uplift, labelled ``prices_assumed`` in the
    output and on each affected decision. Safety stops are
    never priced here: a hard
    safety gate stays a hard gate, this budgets the discretionary
    interventions around it. Selection is greedy by net benefit
    per minute under the cap (labelled greedy, not knapsack-
    optimal), and episodes whose intervention does not pay even
    without a cap are never selected.
    """
    rows = _rows(rows)
    cap = _finite("minute_budget", minute_budget, 0.0)
    rate = _finite("minute_cost", minute_cost, 0.0)
    base_failure = _finite("failure_cost", failure_cost, 0.0)
    # Base uplift may stay None when every row declares its
    # own; it is resolved per row below so a fully declared
    # log is not forced to invent a base value.
    base_uplift = (None if uplift is None
                   else _prob("uplift", uplift))
    assumed = {}
    prepared = []
    for i, row in enumerate(rows):
        p_raw = _first(row, ("p_failure", "p_fail", "p_error"))
        if p_raw is None:
            raise ValueError("rows[%d] needs p_failure" % i)
        p = _prob("p_failure", p_raw)
        minutes = _finite(
            "intervention_minutes",
            _first(row, ("intervention_minutes", "minutes")), 0.0)
        if minutes <= 0:
            raise ValueError("rows[%d] intervention_minutes must "
                             "be > 0" % i)
        fail_cost = _finite("failure_cost",
                            row.get("failure_cost", base_failure),
                            0.0)
        if row.get("uplift") is not None:
            up, row_assumed = _prob("uplift", row["uplift"]), {}
        elif base_uplift is not None:
            up, row_assumed = base_uplift, {}
        else:
            # Raises unless illustrative_prices fills 1.0.
            up, row_assumed = _resolve_assumption(
                "uplift", None, illustrative_prices,
                "teams intervention_budget")
            assumed.update(row_assumed)
        benefit = p * up * fail_cost - minutes * rate
        prepared.append({
            "id": row.get("id", i), "p_failure": p,
            "intervention_minutes": minutes,
            "expected_benefit": benefit,
            "benefit_per_minute": benefit / minutes,
            "expected_failures_avoided": p * up,
            "uplift": up,
            **_label_fields(row_assumed),
            "selected": False,
        })
    candidates = [p for p in prepared if p["expected_benefit"] > 0]
    candidates.sort(key=lambda p: -p["benefit_per_minute"])
    used = 0.0
    for item in candidates:
        if used + item["intervention_minutes"] <= cap:
            item["selected"] = True
            used += item["intervention_minutes"]
    selected = [p for p in prepared if p["selected"]]
    uplift_range = [min(p["uplift"] for p in prepared),
                    max(p["uplift"] for p in prepared)]
    # Echoed base assumption: the declared base, the
    # illustrative fill when one was used, or None when every
    # row declared its own uplift (see uplift_range/decisions).
    uplift_assumption = (base_uplift if base_uplift is not None
                         else assumed.get("uplift"))
    return {
        "decisions": prepared,
        "selected_ids": [p["id"] for p in selected],
        "intervention_rate": len(selected) / len(prepared),
        "minutes_used": used,
        "minute_budget": cap,
        "expected_net_benefit": sum(p["expected_benefit"]
                                    for p in selected),
        "expected_failures_avoided": sum(
            p["expected_failures_avoided"] for p in selected),
        "uplift_assumption": uplift_assumption,
        "uplift_range": uplift_range,
        "prices": {"minute_budget": cap,
                   "minute_cost": rate,
                   "failure_cost": base_failure,
                   "uplift": uplift_assumption},
        **_label_fields(assumed),
        "selection": "greedy by net benefit per minute; not "
                     "knapsack-optimal",
        "caveat": TEAMS_CAVEAT,
    }


# ------------------------------------------------------------------
# Per-candidate logging adapters
# ------------------------------------------------------------------

def candidate_log_rows(cases, labels=None, case_ids=None, gold=None,
                       groups=None):
    """Candidate-score cases -> one log row per candidate.

    The field study's recurring loss: candidate sets exist
    in-frame and are thrown away, leaving a scalar nobody can
    audit later. This is the schema to log instead: case_id,
    candidate, score, rank, margin_to_top, is_top, and gold /
    group when known. Round-trips through
    :func:`from_candidate_log`.
    """
    cases = [list(c) for c in cases]
    if not cases:
        raise ValueError("cases must not be empty")
    out = []
    for i, scores in enumerate(cases):
        if not scores:
            raise ValueError("cases[%d] must not be empty" % i)
        case_labels = (list(labels[i]) if labels is not None
                       and isinstance(labels[i], (list, tuple))
                       else list(labels) if labels is not None
                       else list(range(len(scores))))
        if len(case_labels) != len(scores):
            raise ValueError("labels length must match scores "
                             "for case %d" % i)
        scores = [_finite("score", v) for v in scores]
        order = sorted(range(len(scores)),
                       key=lambda j: -scores[j])
        top = scores[order[0]]
        gold_label = None
        if gold is not None and gold[i] is not None:
            gold_label = (gold[i] if gold[i] in case_labels
                          else case_labels[int(gold[i])])
        for rank, j in enumerate(order):
            out.append({
                "case_id": (case_ids[i] if case_ids is not None
                            else i),
                "candidate": case_labels[j],
                "score": scores[j],
                "rank": rank,
                "margin_to_top": top - scores[j],
                "is_top": rank == 0,
                "gold": gold_label,
                "is_gold": (gold_label is not None
                            and case_labels[j] == gold_label),
                "group": groups[i] if groups is not None else None,
            })
    return out


def write_candidate_log(rows, path, format=None):
    """Write candidate log rows as CSV or JSONL (by extension)."""
    rows = _rows(rows)
    path = Path(path)
    fmt = format or path.suffix.lstrip(".").lower()
    if fmt == "jsonl":
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, default=str) + "\n")
    elif fmt == "csv":
        fields = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise ValueError("format must be csv or jsonl, got %r" % fmt)
    return str(path)


def from_candidate_log(source):
    """Candidate log rows / CSV / JSONL path -> cases + gold.

    Inverse of :func:`candidate_log_rows`: returns dict with
    cases (score lists in candidate order of first appearance),
    labels per case, case_ids, gold labels (None when unknown)
    and groups. Scores are returned as logged; whether they are
    probabilities, logits or raw scores is the logger's contract
    and is not guessed here.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines()
                    if line.strip()]
        else:
            rows = list(csv.DictReader(text.splitlines()))
            for row in rows:
                row["score"] = float(row["score"])
                if row.get("gold") in ("", "None"):
                    row["gold"] = None
                if row.get("group") in ("", "None"):
                    row["group"] = None
    else:
        rows = _rows(source)
    grouped = {}
    order = []
    for row in rows:
        case_id = row.get("case_id")
        if case_id not in grouped:
            grouped[case_id] = []
            order.append(case_id)
        grouped[case_id].append(row)
    cases, labels, case_ids, gold, groups = [], [], [], [], []
    for case_id in order:
        members = grouped[case_id]
        cases.append([float(m["score"]) for m in members])
        labels.append([m["candidate"] for m in members])
        case_ids.append(case_id)
        gold.append(next((m.get("gold") for m in members
                          if m.get("gold") is not None), None))
        groups.append(next((m.get("group") for m in members
                            if m.get("group") is not None), None))
    return {"cases": cases, "labels": labels, "case_ids": case_ids,
            "gold": gold, "groups": groups}


def from_detection_log(rows, score_key="confidence"):
    """Detection rows (image_id, class, confidence) -> cases.

    Ultralytics-style logs carry one row per detection; grouping
    by image and keeping the best score per class yields a
    candidate-score case per image. Caveat stated in the result:
    detections are not mutually exclusive candidates, so a margin
    over classes is a triage signal, not a probability that the
    top class is the only object present.
    """
    rows = _rows(rows)
    grouped = {}
    order = []
    for i, row in enumerate(rows):
        image = _first(row, ("image_id", "image", "case_id"))
        label = _first(row, ("class", "label", "candidate", "name"))
        score = _first(row, (score_key, "score", "conf"))
        if image is None or label is None or score is None:
            raise ValueError(
                "rows[%d] needs image_id, class and %s"
                % (i, score_key))
        score = _prob(score_key, score)
        if image not in grouped:
            grouped[image] = {}
            order.append(image)
        if score > grouped[image].get(label, -1.0):
            grouped[image][label] = score
    cases, labels = [], []
    for image in order:
        members = sorted(grouped[image].items(),
                         key=lambda kv: -kv[1])
        labels.append([k for k, _ in members])
        cases.append([v for _, v in members])
    return {"cases": cases, "labels": labels, "case_ids": order,
            "caveat": "detections are not mutually exclusive; "
                      "margin is a triage signal, not P(top "
                      "class alone is correct)"}


# ------------------------------------------------------------------
# Threshold-semantics translation
# ------------------------------------------------------------------

_THRESHOLD_SEMANTICS = {
    "confidence_cut": {
        "meaning": "commit when top confidence >= cut",
        "guarantee": "none by itself",
        "not_guaranteed": "error rate, coverage, or that the "
                          "confidence is calibrated",
    },
    "verbalised_0_100": {
        "meaning": "commit when an LLM's stated 0-100 confidence "
                   ">= cut",
        "guarantee": "none; verbalised confidence is a score, "
                     "not a probability, until audited",
        "not_guaranteed": "calibration -- audit discrimination "
                          "before pricing from it",
    },
    "coverage_target": {
        "meaning": "value is alpha: conformal set covers truth "
                   "with probability >= 1-alpha, marginally, "
                   "under exchangeability",
        "guarantee": "marginal coverage of the set",
        "not_guaranteed": "that singleton commits are correct at "
                          "the same rate; filtering to singletons "
                          "changes the conditional error",
    },
    "risk_alpha": {
        "meaning": "certified bound on a named error metric at "
                   "level alpha (Learn-then-Test / CRC style)",
        "guarantee": "the named metric only, under its stated "
                     "assumptions (pre-specified grid/alpha, "
                     "i.i.d. same distribution)",
        "not_guaranteed": "other metrics, shifted distributions, "
                          "or total priced loss (non-monotone in "
                          "threshold)",
    },
    "f1_threshold": {
        "meaning": "cut maximising F1 on a validation set; "
                   "false positives and false negatives weighted "
                   "symmetrically by construction",
        "guarantee": "none",
        "not_guaranteed": "anything about asymmetric costs -- "
                          "scrap vs escape, spam vs missed mail",
    },
    "reject_share": {
        "meaning": "reject/ask the least-confident q share "
                   "(quantile cut)",
        "guarantee": "ask rate by construction, on the "
                     "calibration distribution",
        "not_guaranteed": "error rate, or ask rate under drift",
    },
    "margin_cut": {
        "meaning": "commit when top1-top2 margin >= cut",
        "guarantee": "none by itself",
        "not_guaranteed": "calibration; margin scale depends on "
                          "candidate count and score type",
    },
}


def threshold_semantics_table():
    """What each common threshold actually promises, in one table."""
    return {k: dict(v) for k, v in _THRESHOLD_SEMANTICS.items()}


def translate_threshold(value, semantics):
    """Translate one incumbent threshold into priced language.

    For a calibrated confidence cut c, committing at p >= c is
    priced-consistent exactly when error_cost/ask_cost <=
    1/(1-c): the cut silently assumes that price ratio, and this
    returns it so the team can agree or disagree with their own
    constant. Other semantics return their guarantee boundary
    and what extra input a priced equivalent needs. No semantics
    is converted into another's guarantee.
    """
    if semantics not in _THRESHOLD_SEMANTICS:
        raise ValueError("semantics must be one of %s"
                         % sorted(_THRESHOLD_SEMANTICS))
    value = _finite("value", value)
    if semantics in ("coverage_target", "risk_alpha",
                     "reject_share", "f1_threshold") \
            and not 0.0 <= value <= 1.0:
        raise ValueError("%s value must be in [0, 1], got %s"
                         % (semantics, value))
    info = dict(_THRESHOLD_SEMANTICS[semantics])
    info.update({"value": value, "semantics": semantics,
                 "implied_max_cost_ratio": None,
                 "priced_equivalent_needs": None})
    if semantics in ("confidence_cut", "verbalised_0_100"):
        cut = value / 100.0 if semantics == "verbalised_0_100" \
            else value
        if not 0.0 <= cut < 1.0:
            raise ValueError("confidence cut must be in [0, 1) "
                             "(or [0, 100) verbalised)")
        info["cut_as_probability"] = cut
        info["implied_max_cost_ratio"] = 1.0 / (1.0 - cut)
        info["priced_equivalent_needs"] = (
            "calibrated probabilities plus a stated error:ask "
            "price; audit the log first if calibration is "
            "unmeasured")
    elif semantics == "coverage_target":
        info["priced_equivalent_needs"] = (
            "singleton/empty/multi ask rule priced against gold "
            "(from_prediction_sets); coverage stays the set's "
            "guarantee, not the commit's")
    elif semantics == "risk_alpha":
        info["priced_equivalent_needs"] = (
            "ask rate at the certified threshold and the price "
            "of the insurance asks (certified_threshold reports "
            "both)")
    elif semantics == "f1_threshold":
        info["priced_equivalent_needs"] = (
            "the two error costs F1 weights equally; state scrap "
            "vs escape (or FP vs FN) prices and re-cut")
    elif semantics == "reject_share":
        info["priced_equivalent_needs"] = (
            "error cost per wrong commit to price the budget "
            "door; share alone prices nothing")
    elif semantics == "margin_cut":
        info["priced_equivalent_needs"] = (
            "calibration cases with gold to map margin to error "
            "rate at a stated price (Gate signal='margin')")
    return info


def cases_from_candidate_log(source, route=None):
    """Candidate-log rows/path (teams schema) -> list[Case].
    Per-case error/ask costs, route and score_type are
    preserved when present on dict rows (the teams reader
    itself drops them; paths therefore cannot carry them)."""
    from commit_or_ask.spine import Case
    parsed = from_candidate_log(source)
    extras = {}
    if isinstance(source, (list, tuple)):
        for row in source:
            if isinstance(row, dict):
                extras.setdefault(row.get("case_id"), row)
    out = []
    for i, scores in enumerate(parsed["cases"]):
        extra = extras.get(parsed["case_ids"][i], {})
        out.append(Case(
            id=parsed["case_ids"][i],
            candidates=tuple(parsed["labels"][i]),
            scores=tuple(scores),
            gold=parsed["gold"][i],
            group=parsed["groups"][i],
            error_cost=extra.get("error_cost"),
            ask_cost=extra.get("ask_cost"),
            route=route if route is not None
            else extra.get("route"),
            score_type=extra.get("score_type")))
    return out
