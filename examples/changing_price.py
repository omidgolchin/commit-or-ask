"""The price of a question can change while the system runs.

A person who has just been interrupted three times is dearer to ask than one
who is free. Pass the price of this moment and the cutoff moves with it.

Run: python examples/changing_price.py
"""

import random

from commit_or_ask import Gate


def make_log(n, seed):
    """Synthetic log: two options, and the score is honest."""
    rng = random.Random(seed)
    cases, answers = [], []
    for _ in range(n):
        top = 0.5 + 0.5 * rng.random()
        cases.append([top, 1.0 - top])
        answers.append(0 if rng.random() < top else 1)
    return cases, answers


def price_of_asking(recent_questions):
    """Your rule, in the same unit as error_cost. Here: each recent
    question makes the next one half as dear again."""
    return 1.0 * 1.5 ** recent_questions


def main():
    gate = Gate(signal="top1", score_type="probabilities", cost_ratio=20,
                answer_reliability=1.0)
    gate.fit(*make_log(2000, seed=0))

    recent_questions = 0
    print("score  price of asking  cutoff  decision")
    for score in [0.90, 0.90, 0.90, 0.90, 0.90, 0.90]:
        price = price_of_asking(recent_questions)
        decision = gate.decide([score, 1.0 - score], error_cost=20,
                               ask_cost=price)
        print("%.2f   %15.2f  %6.2f  %s"
              % (score, price, decision.threshold, decision.action))
        recent_questions += decision.action == "ask"


if __name__ == "__main__":
    main()
