# Arm A protocol — sequential damage on real 3+ hop QA (FROZEN)

Frozen 2026-12-23 before any episode in this directory was run
(data download and schema inspection only). $0/CPU. Nothing
pushed/published/sent. No edits to `src/` or `docs/`.
Sign: (treatment − control) loss in ask-units/episode;
negative is good. Materiality (SESOI): 0.01 ask-units/step,
i.e. 0.01 × mean steps/episode per episode, with 95% CI
excluding 0 = material; CI inside ±SESOI = negligible;
otherwise inconclusive (same rule as verification-2026-12-22).

## Question

On real multi-hop QA with 3–4 hops (HotpotQA was 2), does the
`(1 + damage)` factor in weight `err × (1 + damage)` add value
beyond `err`-only weighting, at matched ask rates? Prior real
result (HotpotQA): damage 0.084, contrast point-harmful
+0.012/+0.017/+0.040 at budgets 0.15/0.10/0.25, CIs include 0.
Synthetic result: material benefit only at strong measured
damage (≳0.15). This arm tests whether longer real chains
(and pre-stated strong-contamination variants) reach that
regime.

## Data and licences

- Primary: MuSiQue-Ans v1.0 (Trivedi et al., TACL 2022),
  distributed by the authors under **CC BY 4.0**
  (github.com/StonyBrookNLP/musique README/LICENSE; seed
  datasets carry their own terms, noted by the authors).
  Official download is a Google Drive archive; fetched instead
  from the Hugging Face mirror `bdsaglam/musique` pinned at
  revision `22873a405dd809893b22ada0b499299fb612d2df`
  (mirror itself carries no licence field; upstream licence
  above governs). Files `musique_ans_v1.0_train.jsonl`,
  `musique_ans_v1.0_dev.jsonl`; SHA-256 recorded in results.
  Data are NOT committed to the repo (downloaded to /tmp).
- 2WikiMultiHopQA considered and not used as primary: it is a
  2-hop dataset (supporting titles = 2), so it cannot test the
  3+ hop question; its repo licence is Apache-2.0 with the
  data licence unstated in the README (Wikipedia text
  CC BY-SA underneath). Recorded here so the choice is auditable.

## Population and split

- Pool MuSiQue-Ans train+dev. Primary population: answerable
  questions whose supporting-paragraph count (hops) is 3 or 4,
  with ≥10 candidate paragraphs. Exclusions counted/reported.
- Split half calibration / half test, stratified by hop count,
  seed 20261223. Calibration is always-commit logs, as a real
  log would be; thresholds/weights fit on calibration only.
- Secondary populations (same fitted thresholds where stated):
  (a) 2-hop questions from the same pool/split (context);
  (b) 4-hop-only subset of the primary test set (longer-chain
  subset; thresholds from primary calibration).

## Episode construction (interactive retrieval, real contamination)

Reuses the HotpotQA construction
(`experiments/hotpotqa/run_hotpotqa.py`,
`experiments/sequential-three/common.py`) generalised to
L ∈ {3,4} hops over MuSiQue's candidate paragraphs:

- Each hop: TF-IDF cosine (sublinear tf, idf over the
  question's candidate docs, same code) of a query against
  every not-yet-committed paragraph; candidate scores are
  these cosines; score for the gate is the top1−top2 margin;
  commit = top pick unless asked. Picks are distinct.
- Gold at a hop: picked paragraph `is_supporting` (any
  supporting paragraph counts, order-free, as HotpotQA).
- Ask (oracle, reliability 1): pay 1, commit the
  highest-scored remaining supporting paragraph; if none
  remains, keep the top pick (charged as wrong if wrong).
- Loss: 1 per ask + 20 per wrong hop (flat, disclosed
  experiment loss model, same as prior arms).
- Contamination is real: the query at hop h>0 is conditioned
  on the paragraphs actually committed at earlier hops, so a
  wrong commit steers later retrieval.

## Retriever/query variants (strong-contamination arms, pre-stated)

Each variant gets its own calibration logs, weights and
thresholds (matched regime), same split:

- **V1 standard** (primary): query = question + title+text of
  all committed paragraphs; docs = title+text.
- **V2 chain-only** (strong contamination): hop 0 as V1;
  hop h>0 query = title+text of the *last committed paragraph
  only* (question dropped), so a wrong commit fully steers
  the next hop — the chain-retrieval failure mode.
- **V3 title-only weak retriever**: docs = title only;
  query = question + committed titles. Higher error rates,
  weaker signal.

Measured err/damage per variant are reported so "strong
contamination" is checked, not assumed. No variant is added,
dropped or redefined after seeing contrasts; failures to run
are reported as such.

## Policies, weights, budgets

Buckets by steps remaining after the current hop,
r = L−1−hop ∈ {0,1,2,3} (library bucketing; pools e.g.
hop 0 of 3-hop with hop 1 of 4-hop, both r=2).

From calibration always-commit logs, per bucket r:
`err_r` = wrong rate; `damage_r` =
max(0, P(next hop wrong | this hop wrong, r) −
P(next hop wrong | this hop correct, r)), with damage_0 ≡ 0.
Damage is associational (confounded by episode difficulty),
not causal — stated in the report.

Weights: err-only `w_r = err_r`; err+damage
`w_r = err_r × (1 + damage_r)`; position `w_r = 1 + 0.5r`
(context); independent flat (context); never-ask (context).
Thresholds: identical budget-quantile construction for every
weighted arm — base = budget quantile of calibration margins
divided by bucket weight, threshold_r = base × w_r — so ask
rates are matched by construction on calibration; achieved
test ask rates reported next to every loss, and any contrast
pair differing by >0.5pp ask rate is flagged.

Budgets (ask rate per step): **0.15 primary**, 0.10 and 0.25
secondary. Cost ratio 20 throughout.

## Estimand, inference, power

- Primary contrast: `err×(1+damage)` − `err-only`, V1,
  primary population, budget 0.15. All other
  variant/budget/population cells are secondary/context.
- Paired test episodes (same questions, deterministic
  policies); cluster bootstrap over whole episodes, 5,000
  resamples, percentile 95% CI, seed fixed in script.
- Report per cell: n, mean steps, loss/episode per arm, ask
  rate per arm (and by bucket for primary), contrast delta,
  CI, paired SD, ask-rate difference, err/damage by bucket,
  never-ask hop accuracy and next-hop accuracy given
  correct vs wrong commit (contamination check).
- Power: MDE80 = 2.8 × paired SD / √n_test; required n for a
  materiality-sized effect = (2.8 × paired SD / SESOI_ep)².
  A priori, from the HotpotQA damage contrast (paired SD
  0.99 at budget 0.15, 1.69 at 0.25) and SESOI_ep ≈ 0.033
  (≈3.3 steps), required n_test ≈ 7,200 at SD 1.0 — more
  than the ≈3,300 test episodes expected here (3–4 hop pool
  ≈6,700). **This arm is therefore pre-labelled a pilot for
  materiality-sized effects**: it can resolve effects
  ≳1.5× materiality, and a CI including 0 must be read as
  inconclusive, not as proof of no value. The paired-SD-based
  MDE/required-n are recomputed from the observed contrast
  and reported per cell (descriptive, formula pre-stated).

## Verdict rule

Damage "adds value on real 3+ hop data" only if the primary
contrast is material-negative (≤ −SESOI_ep, CI excluding 0).
Material-negative only in V2/V3 or the 4-hop subset =
value confined to strong-contamination conditions, stated as
such. Point-harmful or inconclusive primary = no demonstrated
real-data value at 3–4 hops either, extending the HotpotQA
finding; negatives reported with the same prominence.
