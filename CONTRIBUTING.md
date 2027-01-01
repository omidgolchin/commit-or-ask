# Contributing

Issues and pull requests are welcome.

- Release, scope and evidence rules are in [AGENTS.md](AGENTS.md).
- Run tests before submitting: `pip install . pytest && python -m pytest`,
  and the same inside `labs/` if you touched it.
- Zero runtime dependencies is a design constraint; please keep it.
- New claims in the README need a reproducible source (test, example,
  or experiment report) and honest limits stated alongside.
- Thresholds must be fitted on calibration data only; evaluation code
  must not tune on test data.
