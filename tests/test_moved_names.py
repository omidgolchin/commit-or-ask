"""Names that moved to commit-or-ask-labs say so."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(code, *paths):
    return subprocess.run(
        [sys.executable, "-S", "-c",
         "import sys; sys.path[:0] = %r\n%s"
         % ([str(ROOT / p) for p in paths], code)],
        capture_output=True, text=True)


def test_without_labs_the_error_names_the_package():
    out = run("from commit_or_ask import SequentialGate", "src")
    assert out.returncode != 0
    assert "moved to the separate package commit-or-ask-labs" in out.stderr


def test_with_labs_the_old_import_works_and_warns():
    out = run("import warnings; warnings.simplefilter('always')\n"
              "from commit_or_ask import SequentialGate\n"
              "print(SequentialGate.__module__)", "src", "labs/src")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "commit_or_ask_labs.sequential"
    assert "DeprecationWarning" in out.stderr


def test_core_never_needs_labs():
    out = run("import importlib, pkgutil, commit_or_ask as c\n"
              "[importlib.import_module('commit_or_ask.' + m.name) "
              "for m in pkgutil.iter_modules(c.__path__) "
              "if m.name != '__main__']\n"
              "[getattr(c, n) for n in c.__all__]\n"
              "assert 'commit_or_ask_labs' not in sys.modules", "src")
    assert out.returncode == 0, out.stderr
