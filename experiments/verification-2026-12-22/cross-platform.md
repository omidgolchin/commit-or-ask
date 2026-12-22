# Cross-platform verification — 2026-12-22 (area 5)

Verdict: **not yet proven on real Windows/macOS** (no such machine
here; CI diff prepared, parent pushes — workflow files cannot go
through the connector). Everything testable locally was tested,
four real Windows failure modes were found and fixed, and the
suite is 130 passed (122 + 8 new in `tests/test_cross_platform.py`).

## CI matrix diff

`ci-cross-platform.diff` in this folder: exact unified diff
against the live `.github/workflows/ci.yml` on main (including
its ubuntu-22.04 pin for Python 3.9, which the matrix keeps),
verified to apply cleanly (`patch -p1`) and to parse as YAML.
Design: 9 jobs, not 15 — an explicit `include` list:
ubuntu/windows/macos × Python 3.9 + 3.13 (floor and ceiling on
every OS; ubuntu 3.9 on ubuntu-22.04), plus ubuntu
3.10/3.11/3.12, preserving today's full ubuntu version
coverage. `fail-fast: false` was
already set. Existing steps need no shell changes: the `run:`
commands are valid in PowerShell (Windows default) and the
smoke-test path uses forward slashes, which Windows accepts.

Caveat for the first CI run: a Nov-2026 write-up of the
actions/python-versions manifest says `ubuntu-latest` moving to
26.04 drops pre-3.10 builds, while windows/macos still offer
3.9 (capped at old patch releases). Unverified here — if the
ubuntu/3.9 job fails at setup-python, that is a runner-image
change, not this library; pin `ubuntu-24.04` for the 3.9 job or
drop 3.9 from CI and say so. The windows/macos 3.9 jobs are the
ones that matter for this area.

## Local probes (before fix → after)

Simulated Windows conditions on Linux: paths with spaces,
CRLF/BOM/CR-only inputs, UTF-16 (Excel "Unicode text"),
Windows-1252 (Excel plain CSV), uppercase extensions,
cp1252-redirected stdout (`PYTHONIOENCODING=cp1252`,
`python -X utf8=0`), non-ASCII labels/groups (café ☕, کلید,
shift-ü), `pathlib.Path` inputs, missing output directories.

Found and fixed:

1. **Uppercase extensions broke format routing.** `.JSONL` was
   parsed as CSV by the CLI and `quick_report` (confusing
   missing-column error), `write_logged_scores("w.JSONL")`
   silently wrote CSV into a .JSONL file, and `wrap_predict`
   rejected `.CSV`/`.JSONL` sinks outright. Windows/Excel users
   produce these routinely. All suffix checks are now
   case-insensitive (`cli._load`, `partial._coerce_source`,
   `wrap_predict`/`_append_sink`, `gate.write_logged_scores`;
   `export_review_queue` already was).
2. **Excel encodings crashed raw.** UTF-16 and cp1252 CSVs died
   with a bare `UnicodeDecodeError`. New `_decode_log_bytes`
   (gate.py, shared by `read_logged_scores` and `from_jsonl`):
   UTF-8/BOM as documented, UTF-16/32 decoded from BOM,
   otherwise Windows-1252 fallback **with a warning naming the
   assumption** (cp1252 is a guess; re-saving as CSV UTF-8
   removes it).
3. **CLI report write had no encoding** (`open(args.out, "w")`
   — the only such site; every other writer already pinned
   utf-8). On Windows that is cp1252: crash or mojibake on
   non-ASCII group/label names, plus CRLF translation. Now
   `encoding="utf-8", newline="\n"`. Same deterministic-newline
   pinning added to JSONL/markdown writers in partial.py and
   gate.py. CSV writers keep the csv module's CRLF dialect
   (standard, Excel-friendly, readers handle it).
4. **Redirected stdout on Windows is cp1252.** `cli.main` now
   reconfigures stdout/stderr to UTF-8 (guarded; captured test
   streams may refuse). Verified: triage with unicode labels
   under `PYTHONIOENCODING=cp1252` emits UTF-8 bytes.
5. **Missing `--out` directory was misreported** as
   "input file not found: <the input that exists>". Now
   "cannot write output: …".
6. **`python -m commit_or_ask` did not work** (no `__main__.py`)
   — the standard fallback when the scripts directory is off
   PATH, common on Windows. Added; README says so.
7. `examples/partial_use.py` wrote to a fixed name in the shared
   temp dir; now a unique `mkdtemp`. The library itself uses
   no temp files (grep-verified).

Already correct, probe-verified: BOM + CRLF + CR-only CSV,
BOM + CRLF JSONL, spaces in input/output paths, Path objects
to all public IO functions, explicit utf-8 on all other
writers, no non-ASCII in source strings, no `os.sep`/hardcoded
`/` path joins in src (examples use `os.path.join`).

## Residual risk

- Real Windows/macOS execution is unproven until the CI diff
  is pushed and green. macOS is arm64; the library is pure
  Python with no dependencies, so architecture risk is minimal.
- No `.gitattributes`: a Windows clone with `core.autocrlf`
  gets CRLF sources/fixtures; readers handle CRLF, so this is
  cosmetic. `* text=auto eol=lf` would normalise it if wanted.
- cp1252 fallback can mojibake a file that is actually some
  other legacy encoding; the warning is the mitigation.
