"""Candidate damage estimators (Arm C). Protocol: PROTOCOL_C.md.

Input: calibration episodes as list of list of (confidence, correct)
with correct True/False/None, always-commit log. Output per arm:
{remaining: damage}. Only the damage number differs across arms;
err/weight/threshold construction stays the library's.
"""
import math

ARMS = ("err_only", "current", "adj_strat", "adj_reg", "se_shrink",
        "gate", "cum", "adj_cum")


def _proxy(steps, t):
    """Difficulty proxy pre-treatment w.r.t. step t."""
    if t == 0:
        return steps[0][0]
    return sum(s[0] for s in steps[:t]) / t


def _pairs(episodes):
    """bucket remaining -> list of (t, wrong_t, [wrong_{t+lag} or None
    for lag 1..remaining], proxy). Episodes may vary in length."""
    buckets = {}
    for steps in episodes:
        n = len(steps)
        for t in range(n):
            rem = n - 1 - t
            if rem == 0 or steps[t][1] is None:
                continue
            downstream = []
            for lag in range(1, rem + 1):
                c = steps[t + lag][1]
                downstream.append(None if c is None else (not c))
            buckets.setdefault(rem, []).append(
                (not steps[t][1], downstream, _proxy(steps, t)))
    return buckets


def _diff(rows):
    """rows: (wrong_t, wrong_down). Returns (unfloored diff, SE, n)
    or (None, None, n) if a conditional group is empty."""
    gw = [d for w, d in rows if w]
    gc = [d for w, d in rows if not w]
    if not gw or not gc:
        return None, None, len(rows)
    pw = sum(gw) / len(gw)
    pc = sum(gc) / len(gc)
    se = math.sqrt(pw * (1 - pw) / len(gw) + pc * (1 - pc) / len(gc))
    return pw - pc, se, len(rows)


def _strat_diff(rows):
    """rows: (wrong_t, wrong_down, proxy). Rank-quintile strata of
    proxy, stratum diffs standardised by pair share over usable
    strata. Returns (diff, coverage) or (None, coverage)."""
    n = len(rows)
    if n < 100:
        return None, 0.0
    order = sorted(range(n), key=lambda i: rows[i][2])
    strata = [[] for _ in range(5)]
    for rank, i in enumerate(order):
        strata[min(4, rank * 5 // n)].append(rows[i])
    total, covered = 0.0, 0
    usable = []
    for s in strata:
        d, _, _ = _diff([(w, dn) for w, dn, _ in s])
        if d is not None:
            usable.append((d, len(s)))
            covered += len(s)
    if not usable or covered < 0.5 * n:
        return None, covered / n
    total = sum(d * k for d, k in usable) / covered
    return total, covered / n


def _reg_diff(rows):
    """OLS next_wrong ~ wrong_t + z + z^2 (z standardised proxy).
    Returns coefficient on wrong_t or None."""
    n = len(rows)
    if n < 30:
        return None
    mu = sum(r[2] for r in rows) / n
    sd = math.sqrt(sum((r[2] - mu) ** 2 for r in rows) / n)
    if sd == 0:
        return None
    # Normal equations for 4 regressors [1, wrong, z, z^2], solved by
    # Gaussian elimination; no numpy dependency in the estimator.
    X = [[1.0, 1.0 if w else 0.0, (p - mu) / sd, ((p - mu) / sd) ** 2]
         for w, _, p in rows]
    y = [1.0 if dn else 0.0 for _, dn, _ in rows]
    k = 4
    A = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(k)]
         + [sum(X[i][a] * y[i] for i in range(n))] for a in range(k)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            return None
        A[col], A[piv] = A[piv], A[col]
        for r in range(k):
            if r != col:
                f = A[r][col] / A[col][col]
                for cc in range(col, k + 1):
                    A[r][cc] -= f * A[col][cc]
    return A[1][k] / A[1][1]


def estimate_damage(episodes):
    """{arm: {remaining: damage}} for every bucket incl. 0."""
    buckets = _pairs(episodes)
    rems = set(buckets) | {0}
    # remaining values present in episodes even if no pairs
    for steps in episodes:
        for t in range(len(steps)):
            if steps[t][1] is not None:
                rems.add(len(steps) - 1 - t)
    # Post-protocol exploratory variants (defined 2026-12-23 after
    # seeing D_small adj_cum bias, before fresh-seed replication in
    # run_replication.py): per-lag SE soft-thresholding of cum sums.
    extra = ("adj_cum_se", "cum_se", "adj_strat_se")
    out = {arm: {} for arm in ARMS + extra}
    for rem in sorted(rems):
        if rem == 0 or rem not in buckets:
            for arm in out:
                out[arm][rem] = 0.0
            continue
        pairs = buckets[rem]
        lag_rows = []
        for lag in range(rem):
            lag_rows.append([(w, down[lag], p) for w, down, p in pairs
                             if down[lag] is not None])
        d1, se1, _ = _diff([(w, dn) for w, dn, _ in lag_rows[0]])
        if d1 is None:
            for arm in out:
                out[arm][rem] = 0.0
            continue
        out["err_only"][rem] = 0.0
        out["current"][rem] = max(0.0, d1)
        adj1, _ = _strat_diff(lag_rows[0])
        out["adj_strat"][rem] = max(0.0, d1 if adj1 is None else adj1)
        reg1 = _reg_diff(lag_rows[0])
        out["adj_reg"][rem] = max(0.0, d1 if reg1 is None else reg1)
        out["se_shrink"][rem] = max(0.0, d1 - se1)
        out["gate"][rem] = max(0.0, d1) if (se1 > 0
                                            and d1 / se1 > 1.96) else 0.0
        cum = 0.0
        adj_cum = 0.0
        cum_se = 0.0
        adj_cum_se = 0.0
        for rows in lag_rows:
            d, se, _ = _diff([(w, dn) for w, dn, _ in rows])
            if d is None:
                continue
            cum += d
            cum_se += d - se
            a, _ = _strat_diff(rows)
            a = d if a is None else a
            adj_cum += a
            adj_cum_se += a - se
        out["cum"][rem] = min(float(rem), max(0.0, cum))
        out["adj_cum"][rem] = min(float(rem), max(0.0, adj_cum))
        out["cum_se"][rem] = min(float(rem), max(0.0, cum_se))
        out["adj_cum_se"][rem] = min(float(rem), max(0.0, adj_cum_se))
        out["adj_strat_se"][rem] = max(
            0.0, (d1 if adj1 is None else adj1) - se1)
    return out


def error_rates(episodes):
    """{remaining: (err, n_known)} as the library computes it."""
    counts = {}
    for steps in episodes:
        n = len(steps)
        for t in range(n):
            if steps[t][1] is None:
                continue
            rem = n - 1 - t
            b = counts.setdefault(rem, [0, 0])
            b[0] += 1
            b[1] += 0 if steps[t][1] else 1
    return {rem: (w / k, k) for rem, (k, w) in counts.items()}


def weights_for(episodes, arm):
    """{remaining: err*(1+damage_arm)} with library half-error floor."""
    dmg = estimate_damage(episodes)[arm]
    out = {}
    for rem, (err, n) in error_rates(episodes).items():
        w = err * (1.0 + dmg.get(rem, 0.0))
        out[rem] = w if w > 0 else 0.5 / n
    return out
