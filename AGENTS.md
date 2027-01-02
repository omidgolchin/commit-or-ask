# Rules for anyone changing this repository

These apply to people and to coding agents alike. To *use* the library from an
agent, read [skills/commit-or-ask/SKILL.md](skills/commit-or-ask/SKILL.md)
instead.

## Releases

- **Only the owner releases.** Never publish to PyPI, tag a version or merge to
  `main` without Omid's explicit approval for that release.
- **At least two weeks between releases.** Collect changes under "Unreleased" in
  `CHANGELOG.md`. The one exception is a fix for a serious bug, released alone.
- **Breaking changes travel together**, in one release, each with a line in the
  changelog that says what to do instead.
- **A removal gets a version number when it is announced, and happens in that
  version.** If it cannot, change the number in the changelog before that
  release goes out.

## Scope

- The main package answers one question: act or ask, and what does the current
  cutoff cost? New ideas start in `labs/`, not in `src/commit_or_ask`.
- `src/commit_or_ask` never imports `commit_or_ask_labs`, except to forward an
  old name that moved there.
- A new domain is an example or a guide, not a new module, unless its
  arithmetic really differs.
- No runtime dependencies in the main package.

## Evidence

- Every claim in the README needs a test, example or report that reproduces it,
  with its limits next to it. Report negative results.
- Fit cutoffs on one part of the data and judge them on another.
- Compare with the cutoff people already use, not only with random asking.
- Do not name unpublished or confidential work, people or data anywhere in this
  repository, including commit messages.

## Before you finish

```bash
python -m pytest -q
cd labs && python -m pytest -q
```
