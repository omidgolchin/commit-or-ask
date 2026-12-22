# Temperature scaling benefit — verification (2026-12-22)

Protocol + decision rule frozen before running: `PROTOCOL.md`.
Script: `run_temperature.py`; results: `temperature_results.json`.
Per source: T fitted by library `fit_temperature` on a seeded
stratified calibration half only, gate refit on scaled
calibration, all endpoints on the held-out half, paired
bootstrap over cases. New split of each logged-score pool
(stated, not a reproduction of the original cal/test splits).
$0/CPU.

## Verdict: relabel — keep as calibration/legibility, not a gate benefit

By the pre-stated rule: the gate-benefit criterion fails (no
source shows a material budget-door ΔL improvement; one shows
material cost-door worsening), and the calibration criterion
passes overwhelmingly (held-out NLL and ECE improve far beyond
SESOI in all four sources, saturation/threshold legibility
improves where scores were saturated). So `fit_temperature` /
`apply_temperature` stay, labelled exactly that way — which is
mostly what the docs already said ("fixes margin
scale/readability, not promised ΔL"); this verification turns
that from a disclaimer into measured numbers, and adds the
warning that the price door can get worse. Removing them would
also re-break the `check_scores` remedy path (the warning says
"divide by a temperature"; the library should ship the tool).

One defect was found and fixed en route (below); the table is
from the rerun after the fix. The first run is disclosed there.

## Results (scaled − unscaled, held-out; negative ΔL/NLL good)

| source (score kind) | T | ΔNLL [CI] | ECE unscaled→scaled | ΔAUROC [CI] | ΔΔL budget-10% [CI] | ΔΔL cost-20 [CI] | margins >0.99 |
|---|---|---|---|---|---|---|---|
| BANKING77 NB top-10 (n_test 2,542) | 2.01 | −0.168 [−0.207, −0.131] | 0.103→0.019 | +0.001 [−0.001, +0.002] | +0.005 [−0.039, +0.047] | +0.011 [−0.014, +0.036] | 0.55→0.27 |
| FEVER NB (1,501) | 4.80 | −0.726 [−0.834, −0.618] | 0.259→0.041 | +0.001 [0.000, +0.002] | −0.011 [−0.076, +0.052] | 0.000 [−0.003, +0.003] | 0.21→0.001 |
| AG News centroid cosines as logits (3,800) | 0.011 | −0.876 [−0.904, −0.845] | 0.586→0.044 | −0.002 [−0.003, 0.000] | −0.005 [−0.043, +0.031] | +0.016 [−0.001, +0.029] | 0→0.17 |
| AG News NB (3,800) | 7.59 | −0.897 [−1.042, −0.754] | 0.082→0.032 | −0.002 [−0.005, 0.000] | −0.013 [−0.047, +0.018] | **+0.049 [+0.002, +0.100]** | 0.91→0.24 |
| HotpotQA hop-2 cosines as logits (3,695) | 0.058 | −0.544 [−0.581, −0.506] | 0.408→0.125 | **−0.010 [−0.013, −0.008]** | −0.065 [−0.132, +0.003] | 0 (both always-ask) | 0→0.006 |

SESOIs pre-stated: ΔL 0.02, AUROC 0.005, NLL 0.01, ECE 0.01.
AG News counts once toward the 4-source rule (two score sets,
same cases). Achieved budget-door ask rates matched within
0.5pp everywhere (HotpotQA scaled asked 0.5pp more, priced in
its ΔL). Accuracy is unchanged by construction (top candidate
never moves) and was verified identical per arm.

Reading:

- **Calibration benefit is large and general.** NLL improves
  0.17–0.90 (17–90× SESOI), ECE collapses, in both directions
  of T (softening saturated NB, T=2–7.6; sharpening cosine
  scores, T=0.011–0.058). This is the function doing its
  stated job on held-out data, not just calibration fit.
- **Legibility benefit where saturated.** Margin>0.99 share
  0.55→0.27 (BANKING77), 0.91→0.24 (AG NB), 0.21→0.001
  (FEVER); cost-20 thresholds move off 1.0 (FEVER 1.00→0.78,
  AG NB 1.00→0.81, BANKING77 0.998→0.909). HotpotQA cost-20
  stays always-ask either way — temperature does not rescue a
  weak signal at a high price.
- **No gate benefit demonstrated.** Budget-door ΔΔL is
  null-to-tiny in 4 of 5 arms; HotpotQA's −0.065 has CI
  including 0 and comes with worse AUROC and +0.5pp asks, so
  it does not meet the rule. Margin AUROC (error ranking)
  barely moves, and where it moves materially it worsens
  (HotpotQA −0.010). NLL-optimal T optimises probability
  calibration, not error ranking: scaling re-ranks margins
  across cases only through candidate-set structure, and
  apparently not for the better here.
- **Price door can worsen.** AG News NB cost-20 ΔL worsens
  +0.049 [CI excludes 0]: the unscaled saturated rule
  (threshold ≈1.0, ask whenever not fully saturated, 39.5%
  asks) transferred better than the scaled calibration-optimal
  threshold (0.81, 31.8% asks, wrong commits 1.58→2.21/100).
  AG centroid cost-20 point-worsens too (+0.016). Budget door
  (matched asks) is neutral — the harm is threshold transfer
  at a price, not ranking. Docs now say: re-check ΔL after
  scaling, especially the price door; do not scale by default.

## Defect found + fixed: silent grid-boundary optimum

First run: AG News centroid T came back exactly 0.05, the
default grid floor — the NLL optimum for cosine-scale scores
is far below it, and `fit_temperature` silently returned the
boundary as if optimal. Fix (local, not pushed): the default
grid now extends past either end while the optimum sits on the
boundary (limits 1e-4 / 1e4); a user-supplied grid is respected
but a boundary optimum sets `at_grid_boundary=True` in the
result and issues a UserWarning. Rerun after the fix: AG
centroid T=0.011 (interior), all other sources' T unchanged
(they were interior), HotpotQA arm added (it had crashed the
first run on 21 single-candidate cases, now excluded and
counted in the results JSON). Tests added for both behaviours.

## Source notes / limits

- BANKING77: top-10 truncated logged scores; 84/2,536
  calibration cases known-wrong and excluded from the NLL fit
  (library behaviour), kept for gate correctness. Full-77
  scores exist only for 500 cases; top-10 is the usable pool.
- AG News centroid: cosines treated as logits is what
  `fit_temperature` mechanically does; with
  `score_type="scores"` scaling is a pure rescaling and
  provably cannot change ranking or ΔL (threshold rescales
  exactly) — temperature is only meaningful on the
  softmax/logits reading. NB arm reconstructed with the
  original run.py recipe on the official test pool.
- HotpotQA: hop-1 is multi-gold (two supporting paragraphs)
  and `fit_temperature` cannot express that; the arm is hop-2
  conditional on an oracle gold hop-1 commit (single remaining
  gold, 9 candidates, TF-IDF cosines). That conditioning is a
  limit on generality, stated wherever cited.
- One split per source, weak hand-rolled models by design,
  reliability 1.0. ΔL CIs are wide relative to the 0.02 SESOI
  on FEVER/BANKING77 — "no benefit demonstrated", not "benefit
  disproven at small sizes". The calibration effects are so
  large that split choice cannot explain them.

## Code/doc fixes applied locally (not pushed)

- `fit_temperature`: boundary extension + `at_grid_boundary`
  flag/warning (above); docstring now carries the verified
  condition map (calibration/legibility yes, ΔL benefit no,
  price door can worsen, re-check after scaling).
- README / docs/usage.md / docs/api.md temperature text
  relabelled with these numbers; admission-gate note updated.
- Tests: boundary extension (cosine-scale optimum found below
  0.05), user-grid boundary flagged+warned, interior flag
  False. Full suite after these changes: 132 passed (concurrent verification areas included).
