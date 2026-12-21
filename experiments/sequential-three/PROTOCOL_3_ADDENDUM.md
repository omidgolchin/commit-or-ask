# Protocol 3 addendum (2026-12-21, before any Exp3 results)
Implementation only: MiniLM input truncated to 256 chars / 64 tokens
(was 512/128) for CPU feasibility (147,740 texts; measured >6 min per
6,400-text chunk and rising). No design/estimand/policy change.
Retriever remains MiniLM cosine; truncation stated as limit in report.
Partial chunk cache from aborted run deleted, encoding restarted.
