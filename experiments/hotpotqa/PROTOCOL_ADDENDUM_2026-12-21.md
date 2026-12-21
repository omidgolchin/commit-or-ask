# Addendum 2026-12-21 (after first run, before reporting)

Oracle bound defect: per-episode budget rounding
int(0.15*2+0.5)=0 meant the oracle asked nobody at budgets
0.10/0.15 — identical to never-ask, not a bound. Fix: oracle ask
budget allocated globally across test episodes
(total asks = budget * 2 * n_episodes), prioritising hop-1 wrong
commits (never-ask trajectory) then hop-2 wrong commits.
Primary estimand, thresholds, policies, and all non-oracle
numbers are unaffected; oracle rows from run 1 are discarded.
Level dose-response: dev distractor set is all "hard", so by-level
is a single group — reported as such.
