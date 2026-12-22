# Real-data feature testing (2026-12-22)

Every library feature exercised on three real public sources (plus
HotpotQA earlier), $0/CPU, weak hand-rolled models by design so the
gate has errors to price. Data re-downloadable via each `run.py`;
`data/` is gitignored.

| Source | Task | n (cal/test) | Acc | AUROC | Headline |
|---|---|---|---|---|---|
| BANKING77 (CC BY 4.0) | 77-intent | 1,998/3,080 | 0.788 | 0.879 | cost-20 ΔL −3.56, ask 61.8/100 |
| AG News (non-commercial research) | 4-topic | 3,800/3,800 | 0.847 | 0.802 | cost-20 ΔL −2.18, ask 57.8/100 |
| FEVER gold-evidence (CC BY-SA 3.0) | 3-class verdict | 1,499/1,501 | 0.576 | 0.637 | cost-20 always-ask; budget-10% ΔL −0.71 |

Sequential: N/A on all three (single decision per case; episodes
would fabricate structure). Sequential evidence remains HotpotQA +
simulator + tau-bench observational.

## What held
Headline arithmetic reproduced exactly by independent recomputation
on all three; shadow/compare/evaluate mutually consistent; target
doors met ceilings held-out (Banking77) or missed slightly (AG News
selective risk 0.054 vs 0.05; FEVER 0.263 vs 0.25); triage top-50
error rates 52–72% vs 16–42% base; shift alarms fired on real
subgroups and cross-model scores.

## Defects found → fixed in this commit
Performance (pairwise AUROC in bootstrap, O(n²) threshold search,
superlinear grouped_split — compare_signals default extrapolated
>20 min; now ~19s at n=3,800, grouped_split 414s→<0.1s);
labels-shape inconsistency; case_id dropped (queues unjoinable);
silent always-ask and EscalationGate dominated tier; context=
char explosion; grouped-bootstrap unit unstated; threshold
precision rendering; CLI group-split trap; saturation check missed
margin-share case.

## Features added from real friction (admission-gated)
fit_temperature/apply_temperature; write_logged_scores;
score_type="scores" for similarities; answer-reliability
sensitivity rows; review-queue contexts payload.

## Inconclusive / remaining
Signal ranking margin vs top1 vs entropy: tied within intervals on
all three sources (compare_signals recommended=None). Temperature
scaling slightly worse on AG News both directions — helper ships
for legibility, benefit unproven. EscalationGate middle tier is
mathematically dominated under constant tier losses — now warned,
not redesigned (needs capacity/confidence-dependent reliability).
Weak-model ask rates inflate vs production models; no external
user has run the library yet.
