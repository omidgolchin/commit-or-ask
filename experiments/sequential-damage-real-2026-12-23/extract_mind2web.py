"""Extract compact Mind2Web train episodes from HF parquet shards.

Protocol: PROTOCOL_B.md (frozen 2026-12-23). This is a data
extraction step only: no accuracy/loss/contrast is computed here.
It is meant to run sandboxed (run-sandboxed) over the downloaded
parquet shards, because the shards are third-party files:

  run-sandboxed --input <parquet_dir> --input <venv_dir> \
      --input extract_mind2web.py --output extracted.jsonl \
      --output extract_stats.json -- \
      <venv_dir>/bin/python extract_mind2web.py <parquet_dir> \
      extracted.jsonl extract_stats.json

Kept per task: website, domain, annotation_id, confirmed_task,
action_reprs, and per action: operation, pos/neg candidates as
{tag, attributes (frozen key subset only), text} where text is
the candidate element's inner text from cleaned_html (matched
by backend_node_id, descendant text, whitespace-collapsed,
truncated to 200 chars). Raw/cleaned HTML is discarded.
Implementation note (2026-12-23, speed only, definitions
unchanged): first extraction version was O(page^2) in text
propagation and kept all attribute keys (~1.2 GB output);
killed after 247 tasks with no outcome computed, replaced by
candidate-targeted text collection and the frozen attribute
subset (the only keys the run script reads).
"""
import json
import os
import sys

import pyarrow.parquet as pq

ATTR_KEYS = ("aria_label", "placeholder", "title", "alt", "value",
             "name", "id", "role", "type", "backend_node_id")


def inner_texts(cleaned_html, wanted):
    """Descendant text (collapsed, <=200 chars) per candidate
    backend_node_id, via lxml's C HTML parser. On a 170-action
    profile batch this matched the stdlib HTMLParser version's
    with-text count exactly (68,244) at ~2x speed; definitions
    unchanged. Requires pyarrow + lxml in the venv."""
    from lxml import html as lxml_html
    try:
        tree = lxml_html.fromstring(cleaned_html or "<html></html>")
    except Exception:
        return {}
    texts = {}
    for el in tree.iter():
        node_id = el.get("backend_node_id")
        if node_id in wanted and node_id not in texts:
            text = " ".join(el.text_content().split())[:200]
            if text:
                texts[node_id] = text
    return texts


def compact_candidate(cand, texts, stats, kind):
    attrs = {}
    raw = cand.get("attributes") or "{}"
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except Exception:
        parsed = {}
    attrs = {k: parsed[k] for k in ATTR_KEYS if k in parsed}
    node_id = str(cand.get("backend_node_id") or
                  parsed.get("backend_node_id") or "")
    text = texts.get(node_id, "")
    stats[kind + "_candidates"] += 1
    if text:
        stats[kind + "_with_text"] += 1
    return {"tag": cand.get("tag") or "", "attributes": attrs,
            "text": text}


def main(parquet_dir, out_path, stats_path):
    stats = {"tasks": 0, "actions": 0, "pos_candidates": 0,
             "pos_with_text": 0, "neg_candidates": 0,
             "neg_with_text": 0, "actions_no_pos": 0,
             "actions_multi_pos": 0, "extra_pos_dropped": 0,
             "websites": set(), "domains": set(),
             "neg_count_min": None, "neg_count_max": 0,
             "neg_count_sum": 0}
    shards = sorted(f for f in os.listdir(parquet_dir)
                    if f.endswith(".parquet"))
    with open(out_path, "w") as out:
        for shard in shards:
            pf = pq.ParquetFile(os.path.join(parquet_dir, shard))
            cols = ["website", "domain", "annotation_id",
                    "confirmed_task", "action_reprs", "actions"]
            for batch in pf.iter_batches(batch_size=16, columns=cols):
                for row in batch.to_pylist():
                    stats["tasks"] += 1
                    stats["websites"].add(row["website"])
                    stats["domains"].add(row["domain"])
                    actions = []
                    for act in row["actions"] or []:
                        stats["actions"] += 1
                        pos = act.get("pos_candidates") or []
                        neg = act.get("neg_candidates") or []
                        if not pos:
                            stats["actions_no_pos"] += 1
                        if len(pos) > 1:
                            stats["actions_multi_pos"] += 1
                            stats["extra_pos_dropped"] += len(pos) - 1
                        n_neg = len(neg)
                        stats["neg_count_sum"] += n_neg
                        stats["neg_count_max"] = max(
                            stats["neg_count_max"], n_neg)
                        stats["neg_count_min"] = (
                            n_neg if stats["neg_count_min"] is None
                            else min(stats["neg_count_min"], n_neg))
                        wanted = {str(c.get("backend_node_id"))
                                  for c in pos[:1] + neg}
                        texts = inner_texts(
                            act.get("cleaned_html"), wanted)
                        actions.append({
                            "operation": act.get("operation") or {},
                            "pos": [compact_candidate(c, texts, stats,
                                                      "pos")
                                    for c in pos[:1]],
                            "neg": [compact_candidate(c, texts, stats,
                                                      "neg")
                                    for c in neg],
                        })
                    out.write(json.dumps({
                        "website": row["website"],
                        "domain": row["domain"],
                        "annotation_id": row["annotation_id"],
                        "confirmed_task": row["confirmed_task"],
                        "action_reprs": row["action_reprs"],
                        "actions": actions,
                    }) + "\n")
    stats["websites"] = sorted(stats["websites"])
    stats["domains"] = sorted(stats["domains"])
    stats["n_websites"] = len(stats["websites"])
    stats["n_domains"] = len(stats["domains"])
    stats["neg_count_mean"] = (stats["neg_count_sum"] /
                               max(1, stats["actions"]))
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps({k: v for k, v in stats.items()
                      if k not in ("websites", "domains")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
