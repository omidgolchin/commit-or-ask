# τ-bench sequential commit-or-ask — feasibility (2026-12-21)

> Note added 2026-12-21 (after the observational run): the
> $0 / CPU-only constraints below were this project's compute
> budget (no paid APIs, CPU only), not properties of τ-bench.
> The observational run that followed (`../sequential-three/
> REPORT_2_taubench.md`) compared estimated vs independent
> allocation, not the allocated vs independent estimand framed
> in §5 below. The original text is unchanged.

Feasibility research only, under a $0 / CPU-only / ≤200 MB-download
constraint set. No experiment was run and no paid API used (one
shallow clone of the original τ-bench repo, 66 MB on disk, inspected
read-only and not executed).

## Verdict

**Infeasible as specified** — $0 / CPU-only, no paid APIs, downloads
≤200 MB — for the interventional sequential experiment
(per-step candidate scores → gate decides commit vs ask → ask actually
happens → episode continues). Three independent blockers, any one of
which is sufficient:

1. **No per-step candidate scores exist in any published trajectory.**
   The gate's input (≥2 candidate scores per step, `gate.py` requires
   this; `sequential.py` Step = scores + gold) is simply not recorded.
2. **No usable local model, and the available CPU-only hardware
   cannot run one fast enough.** Any tool-calling-capable model
   exceeds the 200 MB download cap by an order of magnitude;
   measured local throughput already ruled local serving out
   (2026-12-20 test, below).
3. **The ask counterfactual needs two live LLMs** (agent + user
   simulator) per episode, or a scripted oracle user that changes the
   estimand. Published trajectories are fixed recordings; asking at
   step t invalidates every recorded step after t, and there is no way
   to continue the episode without generating new agent and user turns.

**Feasible observationally, in degraded form** (exact dataset and
estimand limits in §5): the 1,980 published historical trajectories
plus their embedded gold actions support a *post-hoc* analysis where
"confidence" is constructed by us (not the agent's) and "ask" is an
assumed-cost accounting device (the library's `answer_reliability`
parameter), not an intervention. That estimates gate arithmetic on
recorded behaviour; it does not estimate what asking would have done.

**Feasible interventionally only if constraints change** (§6): an
open-weight model on a free GPU tier (e.g. Kaggle/Modal) sampling K
candidate actions per step, with a scripted or local user simulator.
Not started.

## 1. What the sequential gate needs

From `src/commit_or_ask/sequential.py` and `gate.py`, per episode step:
a list of ≥2 candidate scores (margin/top1/entropy signal derived from
them), a gold candidate or at least known top-choice correctness
(`gold="wrong"` suffices), and — for the interventional version — an
ask action whose answer resolves the step with some reliability and
lets the episode continue on the corrected path. Policies (never-ask,
independent, allocated, oracle) are compared at matched ask budget on
per-episode loss.

So a τ-bench instantiation needs, at each agent decision point:
(a) a candidate set (tools × arguments, plus "respond/ask the user"),
(b) scores over that set from the agent, (c) per-step correctness
against gold, (d) a clarification channel whose answer can change the
trajectory, (e) environment replay/reset so policies see paired
episodes.

## 2. Public code/data/traces: availability and licence

| Asset | Where | Licence | Size / access |
|---|---|---|---|
| τ-bench (original, 2024) code + data + historical trajectories | https://github.com/sierra-research/tau-bench (HEAD `59a200c`) | MIT (LICENSE in repo; verified locally) | Shallow clone 66 MB total; trajectories 52 MB of it. Within the 200 MB download constraint. README warns tasks are outdated, points to τ³-bench. |
| τ²/τ³-bench (maintained line; repo kept the name tau2-bench, now τ-bench 2.0) | https://github.com/sierra-research/tau2-bench | MIT | Full repo reported ~461 MB by a third-party catalog (agentpaywire.com/datasets, unverified by us) — **over the 200 MB download constraint as a full clone**; sparse checkout of one domain would be needed. Python ≥3.12,<3.14, `uv sync`, LiteLLM routing, API keys expected in `.env`. |
| Leaderboard trajectories (τ²/τ³ submissions) | Public S3 bucket referenced from tau2-bench leaderboard docs | MIT repo; trajectory licence not separately stated in what we read | A third-party audit script describes a ~550 MB refresh for telecom alone — over the constraint; individual files could be fetched selectively. Not inspected. |
| Papers | arXiv:2406.12045 (τ-bench), arXiv:2506.07982 (τ²-bench) | — | — |

Domains/tasks: original τ-bench = retail 115 tasks, airline 50 tasks.
τ² adds telecom (114 sampled from 2,285 generated; dual control — the
user simulator has its own tools). τ³/2.0 adds banking_knowledge,
intake, voice, six languages, and fixed airline/retail tasks (retail
114, airline 50 in the English frame). For a commit-or-ask study the
original repo is the only one whose *trajectories* are bundled; the
maintained repo is the right source for *tasks* if running live, but
its tasks differ from the historical trajectories' tasks, so the two
cannot be mixed as if one dataset.

Environment data is bundled JSON (users/products/orders; users/
flights/reservations), fictional, no real customer data. Tools are
deterministic Python functions over an in-memory dict; reward =
SHA-256 of final DB state vs hash after replaying gold actions, plus
required-output substring checks (38/115 retail and 4/50 airline tasks
have required outputs in the original set). **Environment replay is
the one fully feasible component**: reset is reloading JSON, stepping
is deterministic, gold replay is built into the grader. Caveat found
in third-party issue reports (unverified by us): the original
`calculate_reward` replays gold actions through `env.step`, appending
them to the recorded action list and leaving the DB in the gold state —
anyone replaying must snapshot/restore around grading.

## 3. Published trajectories: what is and is not in them

Inspected directly (all four files in `historical_trajectories/`):

| File | Runs | Tasks × trials | Mean reward | Size |
|---|---|---|---|---|
| gpt-4o-retail.json | 460 | 115 × 4 | 0.604 | 10.8 MB |
| gpt-4o-airline.json | 200 | 50 × 4 | 0.420 | 4.1 MB |
| sonnet-35-new-retail.json | 920 | 115 × 8 | 0.692 | 26.5 MB |
| sonnet-35-new-airline.json | 400 | 50 × 8 | 0.460 | 10.9 MB |

Total 1,980 episodes. Each record: `{task_id, trial, reward, traj,
info}` where `info` contains the full task (`instruction`, gold
`actions` with kwargs, `outputs`, `user_id`), `reward_info`
(`r_actions`, `gt_data_hash`), and `user_cost`. `traj` is a message
list (`role`, `content`, `tool_calls`, `tool_call_id`, `name`):
mean ~25–31 messages, ~6–8 tool-call messages per episode, agent cap
30 steps. Final-context size ≈3.2–3.6k tokens (mean trajectory
12.8–14.5k chars) on top of a ~6 KB policy wiki.

**Candidate scores: absent.** No logprobs, no scores, no confidence,
no sampled alternatives anywhere in the records (checked keys across
all messages in all four files; the words logprob/score/confidence/
probability do not appear). This is structural, not an oversight:
the agents were frontier APIs in tool-calling mode, which return the
chosen call, not a distribution over tools×arguments. Even the
maintained τ² runner records chosen actions, messages, reward
components and cost — not candidate distributions. There is no
published τ-bench-family trajectory set known to us that carries
per-step candidate scores; producing them requires running an
open-weight model ourselves and sampling/scoring candidates at each
step.

**Per-step gold: partially constructible, with real ambiguity.**
Gold `actions` are embedded per task (retail mean 5.1 actions/task,
range 0–14; airline mean 3.2, range 0–20; some tasks have zero gold
actions — correct behaviour is no DB change / refusal). But gold is
one valid path, not a per-step label for whatever the agent did:
it includes read actions (e.g. `get_order_details` ×171 across retail
gold paths) that an agent may legitimately do extra, fewer, or in
different order; write actions are the consequential subset
(exchange/return/modify/cancel etc.). Labelling an agent step
"wrong" requires a matching rule (name+kwargs against remaining gold
writes) that will mislabel some legitimate deviations and miss
policy violations that leave the DB unchanged. Final reward is
binary and outcome-only: it does not certify the path.

## 4. Running tasks live on CPU-only hardware: not realistic

Hardware checked 2026-12-21: 4 CPUs, 7.8 GiB RAM, no GPU, Python
3.12.3, no local LLM serving stack installed, and no generative LLM
in the local model cache (embedding models only).

Local-serving test (2026-12-20): Ollama + Qwen2.5-3B on this
4-CPU/~8 GiB hardware took 1m46s for one short question (~0.1 tok/s
under memory pressure). Open-weight experiments need hosted GPU
compute, not this hardware.

Arithmetic against the constraints:

- The 200 MB download constraint excludes every tool-calling-capable model:
  a 3B model at Q4 is ~1.9 GB, 1.5B Q4 ~1 GB, even 0.5B Q4 ~400 MB.
  Models that fit in 200 MB (~≤0.3B quantized) do not do multi-step
  tool calling against a 6 KB policy; expected pass rate ≈0, so
  there would be no correctness variation for a gate to allocate on.
  (Small-model reference points from search: base Qwen3-4B scored
  avg reward 0.056 on τ² telecom test; Qwen2.5-7B needed agentic RL
  to move τ-bench 0.12→0.26. Even 4–7B is weak here; frontier
  pass^1 is 0.42–0.69.)
- Throughput: an episode is ~12 agent turns + ~8 user turns, contexts
  growing to ~4k tokens. At the measured ~0.1 tok/s a single episode
  is hours-to-days; at an optimistic sustained 5 tok/s generation
  with prefill ignored, still tens of minutes per episode — and the
  design needs hundreds of paired episodes × ≥2 policies, with a
  second model (user simulator) that cannot co-reside comfortably in
  7.8 GiB alongside the agent.
- The τ² runner itself expects LiteLLM API keys for agent, user
  simulator, and (in 2.0) an LLM judge for communication checks.
  Pointing LiteLLM at a local Ollama endpoint is supported in
  principle, but that returns to the two blockers above. The
  original τ-bench runner likewise expects OpenAI/Anthropic/Google/
  Mistral keys; its bundled vLLM utilities assume a GPU server.

**Clarification channel**: natively present — "respond to the user"
is an agent action and the simulated user answers from the task
instruction. So the *channel* is not the blocker; the blocker is
that both ends of it are LLMs we cannot run here, and in recorded
trajectories the channel's counterfactual (what the user would have
said if asked at step t, and what the agent would then have done) is
unobserved. Note also what "ask" means here: the user simulator
holds the full hidden instruction, so a clarification can leak
information a real customer might not volunteer, and answer
reliability is a property of the simulator, not of users. Any ask
effect estimated this way is an effect against that simulator.

## 5. Observational version that is feasible at $0/CPU

Exact dataset: the four historical-trajectory files above (1,980
episodes, MIT, 52 MB), with embedded gold actions. Construction:

- **Steps**: agent tool-call messages (mean 5.8–7.7/episode →
  roughly 13k steps total). Optionally restrict to write-tool calls,
  where "commit" is consequential and gold matching is cleanest.
- **Correctness**: step is correct iff its name+kwargs match a
  not-yet-consumed gold action (exact match; report sensitivity to
  name-only matching). Steps with no gold counterpart are "wrong" by
  construction — known mislabelling of legitimate extra reads is why
  write-only restriction matters. Episode reward (binary) is also
  available as an outcome check.
- **Scores**: must be manufactured, since none were recorded. Options,
  in decreasing honesty:
  1. *Cross-trial agreement*: for the same task, how often other
     trials took the same action at the analogous point. Uses future/
     other-episode information — a post-hoc reliability descriptor,
     not a deployable signal; leakage must be stated.
  2. *Embedding scorer*: score each candidate tool (tool name +
     description) against the conversation context with the already-
     cached MiniLM. This gates a *different, much weaker scorer*
     than the agent that produced the trajectory; the top candidate
     will often not be the action actually taken, so "commit" no
     longer means committing to the recorded action.
  3. *Trained correctness predictor* on trajectory features (step
     position, tool type, prior errors…), cross-fitted by task.
     Legitimate as a selective-prediction exercise; the signal is
     ours, fitted on these two frontier models' behaviour.
- **Ask**: accounting only. Proposed loss model as in
  `sequential.py`: ask costs 1 (+ wrong-commit cost with prob.
  1−answer_reliability), wrong commit costs cost_ratio ×
  propagation weight. No trajectory is actually diverted. (The
  observational run that followed used a flat wrong-step cost of
  20 with no propagation multiplier; see the experiment report.)

Estimand, stated plainly: *at matched ask rate, does allocating a
fixed ask budget by steps-remaining (allocated) beat a pooled
threshold (independent) in priced loss, on recorded GPT-4o /
Claude-3.5-Sonnet behaviour, under an assumed ask cost and answer
reliability, with a constructed confidence signal?* Limits: (i) no
causal ask effect — asking might not fix the step, might derail a
correct path, might cost more than 1 unit of user patience; (ii)
propagation is a pricing assumption, not measured contamination —
recorded later steps already reflect the recorded earlier errors, so
"preventing" an early error in accounting does not repair them;
(iii) signal is post-hoc/ours, so results do not transfer to a live
gate on the agent's own uncertainty; (iv) tasks are the outdated
original set (maintainers' warning), 165 tasks, episodes clustered
by task — effective n is closer to 165×2 models than 1,980;
(v) gold-matching mislabels some steps (§3). This is a mechanism/
accounting demonstration on real traces — stronger than the synthetic
simulator in realism of behaviour, weaker than it in identification,
because the simulator at least runs policies interactively on paired
latent episodes.

Power sketch for the observational version: paired per-episode loss
differences over ~660 GPT-4o episodes (or 1,320 Sonnet) clustered in
165 tasks. If paired-difference SD ≈2 ask-units, MDE at 80% power
≈2.8×2/√660 ≈0.22 ask-units/episode ignoring clustering; clustering
by task widens this. A pre-run power calculation on the actual
constructed scores is required before freezing anything; a
confirmatory run below its calculated size would be pilot-grade
at best.

## 6. What would make the interventional version feasible

All outside the stated constraints; none started:

1. **Compute**: free GPU tier (Kaggle/Modal) serving an open-weight
   tool-calling model (≥7B class for non-trivial pass rate; 4B
   scored 0.056 avg reward on τ² telecom). The model download there
   is a >200 MB download somewhere and needs its own approval.
2. **Candidate scores**: sample K candidate actions per step
   (temperature >0) and score by empirical frequency / mean logprob,
   or score a fixed candidate set (all tools + respond) by logprob
   of the tool-name token. This defines the candidate space — a
   design choice with no τ-bench precedent to copy.
3. **User side**: scripted oracle user answering clarifications from
   the task instruction deterministically (estimand = ask effect
   against a perfectly cooperative, fully informed user — an upper
   bound), or a second open model as simulator (estimand = against
   that simulator; doubles compute). The frontier-simulator version
   is paid API and out of scope.
4. **Tasks**: τ² airline+retail (164 tasks) via sparse checkout, or
   original τ-bench (165 tasks, 66 MB, but outdated task set).
   Paired policies share seeds/task order; environment reset is
   deterministic JSON reload (§2). Trials per task set by a power
   calculation on binary reward / priced loss, clustered by task.

## 7. Recommendation

Do not attempt the interventional τ-bench experiment under
$0/CPU/≤200 MB constraints: blockers 1–3 are each decisive and
documented above. If a real-trace sequential result is wanted now,
the §5 observational version is the honest $0 option, labelled with
its estimand limits and preceded by a power calculation. If the
interventional claim is the point, it needs the §6 constraint change
(GPU tier + open model + scripted/simulated user) approved first.

## Sources

- https://github.com/sierra-research/tau-bench — README, LICENSE,
  historical_trajectories/ (inspected locally, shallow clone 66 MB,
  HEAD 59a200c; counts/sizes/keys above measured from the files).
- https://github.com/sierra-research/tau2-bench — README (domains,
  uv/LiteLLM/API-key setup, Python ≥3.12, task counts, 2.0 changes).
- arXiv:2406.12045 (τ-bench), arXiv:2506.07982 (τ²-bench), as cited
  in the repos.
- Hardware specs and installed models: measured 2026-12-21.
  Local-serving throughput: 2026-12-20 test (Ollama + Qwen2.5-3B,
  1m46s/short question on 4 CPU / ~8 GiB RAM).
- Small-model τ-bench reference points and τ² repo size: web search
  results 2026-12-21 (Qwen3-4B τ² telecom avg reward 0.056, HF model
  card; ARTIST Qwen2.5-7B 0.12→0.26; agentpaywire catalog ~461 MB) —
  third-party, marked unverified where relied on.
- Library requirements: `src/commit_or_ask/{gate,sequential}.py`,
  protocol `experiments/PROTOCOL_sequential_2026-12-20.md`.
