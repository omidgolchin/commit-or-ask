"""Is a 0.80 cutoff right for your decision model? (synthetic data)

Decision models (TypeSafe Jev, OpenAI Decisions API, Gemini Decision,
pplx-decider, ...) return a probability for every option. A Choice
answer arrives as {option: probability}, which from_label_scores reads
as is. The answers below are made up so the script runs offline;
replace make_answers() with your own saved answers.

Run:  python examples/decision_model.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from commit_or_ask import Gate, evaluate, from_label_scores

TEAMS = ["billing", "technical", "sales"]


def make_answers(n, seed):
    """Overconfident fake answers: about one in five is wrong."""
    rng = random.Random(seed)
    answers, correct_teams = [], []
    for _ in range(n):
        correct = rng.choice(TEAMS)
        weights = {team: rng.random() for team in TEAMS}
        weights[correct] += rng.choice([0.2, 1.5, 4.0])
        total = sum(w ** 2 for w in weights.values())
        answers.append({t: round(w ** 2 / total, 2)
                        for t, w in weights.items()})
        correct_teams.append(correct)
    return answers, correct_teams


def main():
    answers, correct_teams = make_answers(1200, seed=0)
    cases, gold, _, _ = from_label_scores(
        answers, gold=correct_teams, complete=True)

    # One wrong routing costs as much as 20 human checks, and a human
    # check always settles the case. Use your own two numbers here.
    gate = Gate(score_type="probabilities", cost_ratio=20,
                answer_reliability=1.0)
    gate.fit(cases[:600], gold[:600])
    result = evaluate(gate, cases[600:], gold[600:],
                      incumbent_threshold=0.80)

    yours = result["incumbent"]
    row = yours["by_cost_ratio"][20]
    print("0.80 cutoff: %.1f checks and %.1f wrong routings per 100"
          % (yours["asks_per_100"], yours["wrong_commits_per_100"]))
    print("fitted gate: %.1f checks and %.1f wrong routings per 100"
          % (result["by_cost_ratio"][20]["asks_per_100"],
             result["by_cost_ratio"][20]["wrong_commits_per_100"]))
    print("cost per case: %.2f with 0.80, %.2f with the gate -> %s"
          % (row["incumbent_loss"], row["gate_loss"], row["verdict"]))


if __name__ == "__main__":
    main()
