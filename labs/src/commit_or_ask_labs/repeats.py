"""Turn repeated answers into a score.

For a model that gives no probability and no usable word on how sure it
is. Asking the same question several times gives a stand-in: how often
the answers agree. Agreement measures stability, not truth, so fit a
cutoff on labelled cases before acting on it.

Try the model's own stated confidence first: it takes one call. On public
robot instructions, adding three repeats to it lowered the cost by about
2% for three more calls per case (docs/compare.md).
"""

import json

from .scorefree import agreement_signal

REPEATS_CAVEAT = (
    "Agreement shows that a model is stable, not that it is right. A model "
    "can repeat the same mistake every time.")
# Below this many different scores, a cutoff can only move in big steps.
FEW_LEVELS = 10


def score_from_repeats(answers, stated=None, act_on=None):
    """One case: several answers to the same question -> answer and score.

    answers: the answers as short labels ("red mug", "B", "ask"), the
        first one first. Map free text to labels before calling this.
    stated: the model's own confidence, 0 to 1. When given, the score is
        the average of this and the agreement.
    act_on: for a yes-or-no decision, the answer that means "go ahead",
        such as "clear". The score is then the share of that answer.

    Returns {"answer", "score", "agreement", "repeats",
    "different_answers"}. Without act_on, the answer is the most common
    one; ties go to the one that came first.
    """
    signal = agreement_signal(answers)
    answer, agreement = signal["top_label"], signal["agreement_rate"]
    if act_on is not None:
        answer = act_on
        agreement = sum(a == act_on for a in answers) / signal["n"]
    score = agreement
    if stated is not None:
        stated = float(stated)
        if not 0.0 <= stated <= 1.0:
            raise ValueError("stated confidence must be between 0 and 1, "
                             "got %r" % stated)
        score = (agreement + stated) / 2
    return {"answer": answer, "score": score, "agreement": agreement,
            "repeats": signal["n"],
            "different_answers": signal["distinct"]}


def score_log_from_repeats(rows, act_on=None):
    """A log with one row per answer -> a log with one row per case.

    rows: dicts with "id", "answer" and "truth", and "stated" when the
        model also gave a confidence (the first one counts). Rows that
        share an id (and a model and setting, when given) are repeats of
        one case. Other columns are kept from the first row.
    act_on: as in score_from_repeats.

    Returns {"rows", "repeats": (fewest, most), "warnings"}. A blank
    answer, such as a failed call, counts as its own answer: dropping it
    would make the model look more certain than it was.
    """
    cases = {}
    for number, row in enumerate(rows):
        for name in ("id", "answer", "truth"):
            if name not in row:
                raise ValueError("row %d has no %r column" % (number, name))
        key = (row["id"], row.get("model"), row.get("setting"))
        cases.setdefault(key, []).append(row)
    if not cases:
        raise ValueError("the log has no rows")
    out = []
    for key, repeats in cases.items():
        if len({str(r["truth"]) for r in repeats}) > 1:
            raise ValueError("case %r has more than one truth" % (key[0],))
        if len(repeats) < 2:
            raise ValueError(
                "case %r has one answer. Ask the model the same question "
                "several times and log every answer." % (key[0],))
        stated = repeats[0].get("stated")
        found = score_from_repeats(
            [str(r["answer"]) for r in repeats],
            None if stated in (None, "") else stated, act_on)
        first = {k: v for k, v in repeats[0].items()
                 if k not in ("answer", "truth", "stated")}
        first.update(found,
                     correct=found["answer"] == str(repeats[0]["truth"]))
        out.append(first)
    counts = [r["repeats"] for r in out]
    warnings = level_warnings([r["score"] for r in out])
    if min(counts) != max(counts):
        warnings.append({"code": "uneven_repeats", "message": (
            "Cases have between %d and %d answers, so their scores are not "
            "on the same footing." % (min(counts), max(counts)))})
    return {"rows": out, "repeats": (min(counts), max(counts)),
            "warnings": warnings, "caveat": REPEATS_CAVEAT}


def level_warnings(scores):
    """Warn when scores take few values, or are nearly all the same."""
    scores = list(scores)
    counts = {}
    for score in scores:
        counts[score] = counts.get(score, 0) + 1
    warnings = []
    if len(counts) < FEW_LEVELS:
        warnings.append({"code": "few_score_levels", "message": (
            "The score takes only %d different values, so a cutoff can "
            "only move in %d steps. A second signal, such as a rating of "
            "how clear the request is, would give a finer score." % (len(counts), len(counts)))})
    share = max(counts.values()) / len(scores)
    if share > 0.5:
        warnings.append({"code": "one_score_dominates", "message": (
            "%.0f%% of cases have the same score (%g). No cutoff can "
            "separate them." % (100 * share,
                                max(counts, key=counts.get)))})
    return warnings


def options_from_text(value):
    """Option scores from a log cell: a list, or JSON such as [0.7, 0.3]."""
    if value in (None, ""):
        return None
    options = json.loads(value) if isinstance(value, str) else value
    return [float(v) for v in options]
