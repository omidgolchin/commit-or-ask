# Protocol 3 — stronger retriever (MiniLM) on HotpotQA (frozen 2026-12-21, before run)
Identical to Protocol 1 except retriever: all-MiniLM-L6-v2 ONNX (local HF
cache), cosine of embeddings. Hop1 query=question; hop2 query=question+
committed paragraph title+text (truncated to model max length by tokenizer).
Docs = title+text. Margin = top1-top2 cosine. Same split seed, budgets
0.15 primary/0.10/0.25, cost 20, oracle-ask, noisy 0.85 sensitivity,
estimated weights from calibration as Protocol 1, policies never/
independent/position/estimated, primary estimated-vs-independent paired
bootstrap by question 2,000, match |ask diff|<0.01, claim only CI excl 0.
Power: n=3,703; MDE from observed paired SD reported; prior SD~5 => ~0.23.
Base accuracy per hop + propagation reported (does stronger retriever
change error-by-hop distribution?). Verification: independent recomputation
from saved per-episode losses. No retune after test results.
