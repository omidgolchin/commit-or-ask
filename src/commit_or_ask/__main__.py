"""python -m commit_or_ask -- same CLI as the commit-or-ask
command, for installs where the scripts directory is not on
PATH (common on Windows)."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
