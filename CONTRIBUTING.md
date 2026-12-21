# Contributing

Issues and pull requests are welcome.

- Run tests before submitting: `pip install . pytest && python -m pytest`
- Zero runtime dependencies is a design constraint; please keep it.
- New claims in the README need a reproducible source (test, example,
  or experiment report) and honest limits stated alongside.
- Thresholds must be fitted on calibration data only; evaluation code
  must not tune on test data.
