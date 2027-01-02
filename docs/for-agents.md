# Using commit-or-ask from a coding agent

Coding agents rarely add a new dependency by themselves, so the library also
works as a command that leaves your project untouched:

```bash
uvx commit-or-ask check log.csv --cost-ratio 20 --answer-reliability 1 --json
uvx commit-or-ask audit log.csv --incumbent 0.80 --cost-ratio 20 --answer-reliability 1 --json
```

## Tell your agent about it

Paste this into your project's `AGENTS.md` or `CLAUDE.md`:

```markdown
## Confidence thresholds

Never hard-code a confidence cutoff (such as 0.8) or change one by feel.
Run `uvx commit-or-ask check <log> --cost-ratio <N> --answer-reliability <p> --json`
on past decisions first, and ask me for N and p. If the verdict is `keep_asking`,
keep a person in the loop. Before reusing a cutoff on a new robot, site, task or
model version, run `uvx commit-or-ask-labs recheck-cutoff`. For a comparison in a paper,
run `uvx commit-or-ask-labs compare` instead of writing the statistics by hand.
```

Or copy [skills/commit-or-ask](../skills/commit-or-ask/SKILL.md) into the folder
where your agent looks for skills.

## What the JSON means

`check` returns `verdict`, `weak_spot`, `reason` (a sentence you can show a
person), and costs per case measured in questions. See
[model-check.md](model-check.md). Infinite values are written as `"inf"`.
