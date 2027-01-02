# commit-or-ask-labs

The shelf for experiments. Each module applies the commit-or-ask idea to a
different shape of decision: several steps in a row, sets of answers, robot
actions, experiment screening, inspection bands and others.

Most users do not need this. Start with
[commit-or-ask](../README.md).

```bash
pip install . ./labs    # both, from a clone of the repository
```

```python
from commit_or_ask_labs import SequentialGate
```

## For a paper

```bash
uvx commit-or-ask-labs compare log.csv --cost-ratio 20 --answer-reliability 1 --out results/
```

One log in; the comparison, table, chart and methods paragraph out. See
[docs/compare.md](docs/compare.md).

## What to expect

- Anything here can change or disappear in any release.
- Results so far, including the ones that did not help, are in the guides in
  [docs](docs/).

## How a module leaves the shelf

- **Into commit-or-ask:** it lowered cost on real data that someone other than
  the author supplied, compared with the plain gate, with an interval that
  excludes zero.
- **Out of the repository:** two releases pass and nobody has used it on real
  data.
