# Cold external-user simulation — 2026-12-22 (area 6)

Method: fresh venv in a path with spaces, README only, source
not read first. Own data: a 240-case ticket-router log
(3 candidates, gold known; a no-gold copy for triage). Times
are wall-clock for the command; reading/thinking time noted
where it dominated. Fixes were then made and the tasks re-run
against a reinstall.

## Timed tasks (pre-fix)

| task | time | result |
|---|---|---|
| install (`pip install <clone>` in fresh venv, incl. venv creation) | ~8 s | OK |
| quickstart as written, from a fresh directory | 0.07 s | **FAIL**: `examples/logged_scores.csv` not found — it ships in the repo, not the installed package (README parenthetical says so, but the command is still the first thing a pip-git user tries) |
| quickstart from repo root | 0.10 s | OK, full report; grouped-split warning is loud and clear |
| triage on own no-gold CSV (path with spaces) | 0.08 s | OK, but wrote 50 of 240 rows — the default limit is stated nowhere in the README CLI mention; `--help` reveals it |
| curve on own CSV | 0.08 s | OK |
| priced evaluate `--cost-ratio 20` | 0.10 s | OK; sensitivity rows present |
| priced report `--budget 0.10 --out report.md` | 0.11 s | OK (still shows cost-20 grid — README explains why) |
| README "try it offline" Python verbatim | 0.09 s | OK |
| sequential example from README | — | **BLOCKED**: README names `SequentialGate` and policies but gives no constructor, no episode format, no example. `help()` shows `fit(episodes)` without saying what an episode is. Three plausible guesses (list of (scores, gold) tuples / dicts / score lists) all died with `AttributeError: 'list' object has no attribute 'steps'`. Unblocked only by `dir(commit_or_ask)` → `make_episode` → `help(make_episode)`; then fit/decide/evaluate ran in 0.24 s |

## Friction log

1. **Sequential is undiscoverable from the README** (blocker
   above). The error message taught nothing.
2. **Quickstart's first command needs the clone**, but Install
   leads with `pip install git+…`, which does not provide
   `examples/`. First-run failure for exactly the users the
   install section creates.
3. **CSV column names appear late.** Quickstart says "one row
   per candidate; gold…; group optional" but the actual header
   `case_id,candidate,score,gold,group` is only shown in "Try
   it offline", far below. A user exporting their log at the
   quickstart has to guess or scroll.
4. **Triage default of 50 unstated** in README (see table).
5. Minor: queue CSV has 20 columns including JSON-escaped
   scores/labels — fine for annotators joining back, heavy to
   eyeball. Not changed; the caveat column earning its place
   is worth more.
6. Minor: README integration snippet uses undefined
   `calibration_cases` etc. — reads as pseudocode with the
   comment; left alone.
7. What worked well: `--help` texts are complete and honest;
   no-gold triage/curve need no schema beyond the header;
   evaluate on no-gold degrades to triage report as promised;
   error for missing input file is clean.

## Fixes made

- README: sequential section now has a runnable
  `make_episode` → `fit` → `decide_step` →
  `evaluate_sequential` snippet (re-run verbatim-shaped
  post-fix: 0.36 s, achieved ask rates reported).
- `SequentialGate.fit` / `evaluate_sequential` validate
  episodes and raise `TypeError` naming `make_episode` with a
  worked example, instead of leaking `AttributeError`.
- README quickstart: header names stated up front; bundled-log
  command explicitly needs the clone as working directory;
  triage default 50 stated; encoding/extension behaviour and
  `python -m commit_or_ask` PATH fallback documented (area 5).
- Tests: `tests/test_cross_platform.py` (8 tests) covers the
  sequential error, uppercase extensions, Excel encodings,
  CRLF/BOM/spaces, missing-out-dir message, `python -m`.
  Full suite: **130 passed**.

## Verdict

A cold user reaches a priced report in under a minute of
command time once their CSV header is right, and triage/curve
work first try. The one hard blocker was sequential; it is
fixed in both docs and error message. Remaining first-run
risk is the examples-file path for pip-git installs, now
stated plainly where the command appears.
