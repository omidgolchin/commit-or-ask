"""Post-hoc diagnostics for the Mind2Web constructed-score
failure (labelled post-hoc; no new contrast, no retuning).
Recomputes the frozen TF-IDF scores and reports why the gate
degenerated: margin tie mass at 0, top-score mass at 0, gold
rank distribution, and how often a negative candidate's text is
identical to the gold candidate's text (equivalent-element
mislabel proxy).

Usage: python3 diagnose_mind2web.py <extracted.jsonl>
Writes diagnostics_mind2web.json next to this script.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_mind2web import SEED, scan, fit_idf, episode_steps, \
    tfidf_vec  # noqa: E402


def main():
    path = sys.argv[1]
    meta, _, _ = scan(path)
    meta.sort(key=lambda e: e["annotation_id"])
    rng = random.Random(SEED)
    order = list(range(len(meta)))
    rng.shuffle(order)
    cal_ids = {meta[i]["annotation_id"]
               for i in order[:len(order) // 2]}
    idf = fit_idf(path, cal_ids)
    cache = {}
    stats = {}
    for split in ("cal", "test"):
        stats[split] = {"steps": 0, "margin_zero": 0,
                        "top_score_zero": 0, "gold_score_zero": 0,
                        "gold_rank_sum": 0, "gold_top10": 0,
                        "gold_top50": 0, "identical_neg_text": 0,
                        "margin_quantiles": []}
    margins = {"cal": [], "test": []}
    with open(path) as fh:
        for line in fh:
            row = json.loads(line)
            steps, _ = episode_steps(row)
            if len(steps) < 2:
                continue
            split = ("cal" if row["annotation_id"] in cal_ids
                     else "test")
            st = stats[split]
            for query, cands in steps:
                q = tfidf_vec(query, idf, cache)
                scores = []
                for text in cands:
                    vec = tfidf_vec(text, idf, cache)
                    if len(vec) < len(q):
                        s = sum(v * q.get(t, 0.0)
                                for t, v in vec.items())
                    else:
                        s = sum(v * vec.get(t, 0.0)
                                for t, v in q.items())
                    scores.append(s)
                ordered = sorted(scores, reverse=True)
                margin = ordered[0] - (ordered[1]
                                       if len(ordered) > 1 else 0.0)
                gold_rank = 1 + sum(1 for s in scores[1:]
                                    if s > scores[0])
                st["steps"] += 1
                st["margin_zero"] += margin == 0.0
                st["top_score_zero"] += ordered[0] == 0.0
                st["gold_score_zero"] += scores[0] == 0.0
                st["gold_rank_sum"] += gold_rank
                st["gold_top10"] += gold_rank <= 10
                st["gold_top50"] += gold_rank <= 50
                st["identical_neg_text"] += any(
                    c == cands[0] for c in cands[1:])
                margins[split].append(margin)
    for split, st in stats.items():
        m = sorted(margins[split])
        st["margin_quantiles"] = {
            str(q): m[min(len(m) - 1, int(q * len(m)))]
            for q in (0.5, 0.75, 0.85, 0.9, 0.95)}
        st["gold_mean_rank"] = st.pop("gold_rank_sum") / st["steps"]
        for key in ("margin_zero", "top_score_zero",
                    "gold_score_zero", "gold_top10", "gold_top50",
                    "identical_neg_text"):
            st[key + "_frac"] = st[key] / st["steps"]
    with open(os.path.join(HERE, "diagnostics_mind2web.json"),
              "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
