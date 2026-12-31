"""Shared validation and bootstrap core (internal).

One home for the helpers every door needs, so a bootstrap island
cannot quietly stay 87x slower than the gate's: finite/range
validation, and percentile bootstrap intervals for a mean --
aggregated multinomial type counts at large unit counts (same
bootstrap distribution, different random stream, so seeded CI
endpoints may move within Monte Carlo error; point estimates
never move), batched ``choices()`` draws below that, never a
per-draw ``randrange`` loop. ``gate`` re-exports these names, so
existing ``from .gate import _validate_n_boot`` style imports
keep working; new code imports from here.
"""

import math
import operator
import random


def _is_missing(value):
    """None, blank string, or NaN-like (float NaN, pandas NaT/NA)."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if type(value).__name__ in ("NaTType", "NAType"):
        return True
    try:
        return bool(value != value)  # NaN is unequal to itself
    except Exception:
        return False


def _as_finite_float(value, name):
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        raise ValueError("%s must be a finite number, got %r"
                         % (name, value))
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a finite number, got %r"
                         % (name, value))
    if not math.isfinite(out):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return out


def _validate_cost_ratio(value, name="cost_ratio"):
    out = _as_finite_float(value, name)
    if out <= 0:
        raise ValueError("%s must be positive, got %r" % (name, value))
    return out


def _validate_price(value, name):
    out = _as_finite_float(value, name)
    if out < 0:
        raise ValueError("%s must be non-negative, got %r"
                         % (name, value))
    return out


def _validate_reliability(value, name="answer_reliability"):
    out = _as_finite_float(value, name)
    if not 0.0 <= out <= 1.0:
        raise ValueError("%s must be in [0, 1], got %r" % (name, value))
    return out



def _validate_n_boot(n_boot):
    """n_boot=0 means 'no bootstrap interval'; negative is an error."""
    if isinstance(n_boot, bool) or type(n_boot).__name__ == "bool_":
        raise ValueError("n_boot must be a non-negative integer")
    try:
        out = operator.index(n_boot)
    except TypeError:
        as_float = _as_finite_float(n_boot, "n_boot")
        if as_float != int(as_float):
            raise ValueError("n_boot must be a non-negative integer")
        out = int(as_float)
    if out < 0:
        raise ValueError(
            "n_boot must be >= 0 (0 means no bootstrap interval), "
            "got %r" % (n_boot,))
    return out


def _validate_top_k(top_k):
    if top_k is None:
        return None
    if isinstance(top_k, bool) or type(top_k).__name__ == "bool_":
        raise ValueError("top_k must be a positive integer or None")
    try:
        out = operator.index(top_k)
    except TypeError:
        as_float = _as_finite_float(top_k, "top_k")
        if as_float != int(as_float):
            raise ValueError("top_k must be a positive integer or None")
        out = int(as_float)
    if out < 1:
        raise ValueError("top_k must be a positive integer or None")
    return out


def _validate_unit_interval(value, name):
    out = _as_finite_float(value, name)
    if not 0.0 <= out <= 1.0:
        raise ValueError("%s must be in [0, 1], got %r" % (name, value))
    return out



def _binomial(rng, n, p):
    """Binomial(n, p) draw by inversion from the mode (chop-down).

    Intervals of length pmf(k) partition [0, 1] in decreasing-pmf
    order starting at the mode; a uniform draw lands in one.
    Expected steps O(sqrt(n p q)) instead of O(n) Bernoulli
    trials, exact distribution (no normal approximation), and
    available on every supported Python -- random.binomialvariate
    is 3.12+. Used only by the aggregated bootstrap below.
    """
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if p > 0.5:
        return n - _binomial(rng, n, 1.0 - p)
    q = 1.0 - p
    mode = int((n + 1) * p)
    if mode > n:
        mode = n
    log_pmf_mode = (math.lgamma(n + 1) - math.lgamma(mode + 1)
                    - math.lgamma(n - mode + 1)
                    + mode * math.log(p)
                    + (n - mode) * math.log(q))
    pmf_mode = math.exp(log_pmf_mode)
    u = rng.random()
    if u <= pmf_mode:
        return mode
    cumulative = pmf_mode
    down = up = mode
    pmf_down = pmf_up = pmf_mode
    ratio_down = q / p
    ratio_up = p / q
    while down > 0 or up < n:
        next_down = (pmf_down * (down / (n - down + 1))
                     * ratio_down) if down > 0 else -1.0
        next_up = (pmf_up * ((n - up) / (up + 1))
                   * ratio_up) if up < n else -1.0
        if next_down >= next_up:
            down -= 1
            pmf_down = next_down
            cumulative += pmf_down
            if u <= cumulative:
                return down
        else:
            up += 1
            pmf_up = next_up
            cumulative += pmf_up
            if u <= cumulative:
                return up
    return up  # cumulative rounding at the far tail


# Above this many resampling units, bootstrap means are drawn
# from aggregated type counts instead of per-unit indices (see
# _aggregated_bootstrap_cis). Below it the original index-draw
# sequence is kept, so seeded intervals at ordinary sizes are
# unchanged.
_AGGREGATED_BOOTSTRAP_MIN_UNITS = 2000


def _aggregated_bootstrap_cis(value_lists, unit_counts, n_boot,
                              seed):
    """Bootstrap percentile CIs from aggregated unit types.

    value_lists: per-job per-unit sums; unit_counts: per-unit
    case counts (all 1 for case resampling). Units sharing the
    same (values..., count) tuple are one type; a bootstrap
    resample's type counts are multinomial, drawn as sequential
    binomials. This is the *same* bootstrap distribution as
    resampling units one by one -- per-case delta_L takes only
    a handful of distinct values, so at 100k cases a resample
    is ~8 binomial draws instead of 100k index draws -- but the
    random stream differs, so seeded endpoints at large n move
    within Monte Carlo error. Returns None when there are too
    many distinct types for aggregation to pay (caller falls
    back to index resampling).
    """
    n_units = len(unit_counts)
    types = {}
    for unit in zip(*(list(values) for values in value_lists),
                    unit_counts):
        types[unit] = types.get(unit, 0) + 1
    if len(types) > 128:
        return None
    type_list = list(types.items())  # ((values..., count), freq)
    n_jobs = len(value_lists)
    rng = random.Random(seed)
    means = [[] for _ in range(n_jobs)]
    for _ in range(n_boot):
        remaining = n_units
        remaining_freq = n_units
        totals = [0.0] * n_jobs
        total_count = 0
        for index, (unit, freq) in enumerate(type_list):
            if index == len(type_list) - 1:
                count = remaining
            else:
                count = _binomial(rng, remaining,
                                  freq / remaining_freq)
            remaining -= count
            remaining_freq -= freq
            if count:
                for job in range(n_jobs):
                    totals[job] += count * unit[job]
                total_count += count * unit[-1]
        for job in range(n_jobs):
            means[job].append(totals[job] / total_count)
    cis = []
    for job_means in means:
        job_means.sort()
        cis.append((job_means[int(0.025 * n_boot)],
                    job_means[min(n_boot - 1,
                                  int(0.975 * n_boot))]))
    return cis


def _bootstrap_mean_ci_from_units(unit_sums, unit_counts, n_boot,
                                  seed):
    """Percentile CI for a mean, resampling whole units.

    unit_sums/unit_counts are per-unit aggregates (a unit is one
    case, or one whole group). At >= _AGGREGATED_BOOTSTRAP_MIN_
    UNITS units with few distinct unit types, resamples come
    from aggregated multinomial type counts (same bootstrap
    distribution, different random stream; see
    _aggregated_bootstrap_cis) -- index resampling at
    n_boot=1000, n=100k is 100M draws and dominated evaluate().
    Below that (or with too many distinct types to aggregate),
    resamples are drawn with choices() in bounded blocks: same
    random sequence as one giant choices() call, without
    materialising n_units * n_boot draws at once.
    """
    if len(unit_counts) >= _AGGREGATED_BOOTSTRAP_MIN_UNITS:
        cis = _aggregated_bootstrap_cis([unit_sums], unit_counts,
                                        n_boot, seed)
        if cis is not None:
            return cis[0]
    rng = random.Random(seed)
    n_units = len(unit_sums)
    means = []
    block = max(1, 200000 // n_units)
    done = 0
    if all(count == 1 for count in unit_counts):
        while done < n_boot:
            take = min(block, n_boot - done)
            draws = rng.choices(unit_sums, k=n_units * take)
            means.extend(
                sum(draws[start:start + n_units]) / n_units
                for start in range(0, len(draws), n_units))
            done += take
    else:
        sum_of = unit_sums.__getitem__
        count_of = unit_counts.__getitem__
        while done < n_boot:
            take = min(block, n_boot - done)
            indices = rng.choices(range(n_units),
                                  k=n_units * take)
            for start in range(0, len(indices), n_units):
                chunk = indices[start:start + n_units]
                means.append(sum(map(sum_of, chunk))
                             / sum(map(count_of, chunk)))
            done += take
    means.sort()
    return (means[int(0.025 * n_boot)],
            means[min(n_boot - 1, int(0.975 * n_boot))])


def _unit_aggregates(values, groups):
    if groups is None:
        return list(values), [1] * len(values)
    by_group = {}
    for value, group in zip(values, groups):
        total, count = by_group.get(group, (0.0, 0))
        by_group[group] = (total + value, count + 1)
    if len(by_group) < 2:
        return list(values), [1] * len(values)
    sums = [total for total, _ in by_group.values()]
    counts = [count for _, count in by_group.values()]
    return sums, counts


def _percentile_ci(means, n_boot):
    """95% percentile interval from bootstrap means (sorted copy)."""
    if not means:
        return None
    ordered = sorted(means)
    return (ordered[int(0.025 * n_boot)],
            ordered[min(n_boot - 1, int(0.975 * n_boot))])


def _bootstrap_mean_ci(values, n_boot, seed):
    """Percentile CI for mean(values): the shared paired bootstrap.

    Aggregated type counts at >= _AGGREGATED_BOOTSTRAP_MIN_UNITS
    values with few distinct types; batched choices() in bounded
    blocks otherwise. Same bootstrap distribution either way;
    the random stream differs from the old per-draw randrange
    islands, so seeded endpoints may move within Monte Carlo
    error. Returns None for n_boot=0 / no values. Callers that
    historically returned (None, None) or a list adapt at the
    call site, keeping their public shape.
    """
    n_boot = _validate_n_boot(n_boot)
    values = list(values)
    if n_boot == 0 or not values:
        return None
    return _bootstrap_mean_ci_from_units(
        values, [1] * len(values), n_boot, seed)


def _bootstrap_mean_cis(value_lists, n_boot, seed):
    """Mean CIs for several aligned lists, one shared draw sequence.

    Paired: the same resampled cases feed every list, identical
    in distribution to bootstrapping each separately with the
    same seed. Aggregated at large n, blocked choices() below.
    """
    n_boot = _validate_n_boot(n_boot)
    value_lists = [list(v) for v in value_lists]
    if n_boot == 0 or not value_lists or not value_lists[0]:
        return [None] * len(value_lists)
    n = len(value_lists[0])
    if n >= _AGGREGATED_BOOTSTRAP_MIN_UNITS:
        cis = _aggregated_bootstrap_cis(value_lists, [1] * n,
                                        n_boot, seed)
        if cis is not None:
            return cis
    means = [[] for _ in value_lists]
    rng = random.Random(seed)
    block = max(1, 200000 // n)
    done = 0
    while done < n_boot:
        take = min(block, n_boot - done)
        indices = rng.choices(range(n), k=n * take)
        chunks = [indices[start:start + n]
                  for start in range(0, len(indices), n)]
        for list_index, values in enumerate(value_lists):
            get = values.__getitem__
            means[list_index].extend(
                sum(map(get, chunk)) / n for chunk in chunks)
        done += take
    return [_percentile_ci(job_means, n_boot)
            for job_means in means]


def _sigmoid(z):
    """Numerically stable logistic sigmoid."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _logit_clipped(p, eps=1e-6):
    """logit(p) with p clipped to [eps, 1-eps] (Platt input)."""
    clipped = min(max(float(p), eps), 1.0 - eps)
    return math.log(clipped / (1.0 - clipped))


def _apply_platt_ab(probs, a, b, eps=1e-6):
    """sigmoid(a * logit(p) + b) per p: the shared Platt apply.

    The two Platt *fits* stay separate on purpose -- referral
    fit_platt uses Platt's smoothed targets, assurance
    recalibrate uses ridge logistic on raw targets with a
    monotone clamp; unifying the fits would change fitted
    numbers. Only this apply transform is shared.
    """
    return [_sigmoid(a * _logit_clipped(p, eps) + b)
            for p in probs]
