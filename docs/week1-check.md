# Week 1 check

Scope is steps 1 and 2. `calibration.py` and `thresholds.py` are stubs. `select` and `run` are listed in `--help` and return not implemented. `git remote -v` is empty.

## Environment

- Python: 3.11.15 (`python --version`, exit 0)
- Step 1 commit: `618e1ef085e756946ef79a82f6400530708170ce`
- Step 2 commit: `622967c5a65fc1d59eacb9da17bfa77dd0e5533e`

This file was written after those two commits so both hashes can be recorded. The pip install used the network. Wi-Fi was not turned off. Pytest used `--disable-socket`. Iris still does the unplugged re-run.

## Commands

| Command | Exit | Result |
| --- | --- | --- |
| `python3.11 -m venv .venv && source .venv/bin/activate && python -m pip install -e '.[dev]'` | 0 | Installed the pinned tree |
| `zeai-triage --help` | 0 | Lists `evaluate`, `select`, and `run` |
| `ruff check .` | 0 | All checks passed |
| `pytest -q --disable-socket` | 0 | 48 passed |
| `grep -rnE` of `src/` for network imports | 1 | No matches |
| `python scripts/generate_fixtures.py --seed 20261109 --out /tmp/a` | 0 | Wrote three CSVs |
| `python scripts/generate_fixtures.py --seed 20261109 --out /tmp/b` | 0 | Byte-identical to `/tmp/a` |
| `zeai-triage evaluate --input examples/synthetic/perfect.csv --score-column score --threshold 0.5 --bins 10 --out out/perfect` | 0 | TP=16 FP=4 TN=16 FN=4 |
| same evaluate without `--overwrite` | 1 | `OUTPUT_EXISTS row=0 column=-` |
| evaluate on a CSV with no `label` column | 2 | `MISSING_COLUMN row=1 column=label` |
| `pytest -q --disable-socket tests/unit/test_fixtures.py tests/unit/test_io.py tests/unit/test_metrics.py` | 0 | 45 passed |

The network-import check was:

```
grep -rnE 'requests|urllib|http|socket' src/
```

`grep` exits 1 when it finds nothing. That is the expected result for this check. The install, help, ruff, pytest, and generate commands exited 0. The second evaluate exited 1. The CSV without a label column exited 2.

## Pytest tail

Full suite:

```
................................................                         [100%]
48 passed in 1.60s
```

Subset:

```
.............................................                            [100%]
45 passed in 1.45s
```

## Evaluate on perfect.csv

`summary.json` metrics at threshold 0.5, 10 bins, 40 rows:

- TP=16, FP=4, TN=16, FN=4
- precision=0.8, recall=0.8, FPR=0.2, FNR=0.2
- ECE=1.3877787807814457e-17, which is <= 1e-12

Outputs written: `summary.json`, `thresholds.csv`, `calibration.csv`. No NaN. `thresholds.csv` is the one supplied threshold, not a searched curve.

## Fixtures

`wc -l examples/synthetic/main.csv` is 1001. A second generate is byte-identical. SHA-256:

| File | SHA-256 |
| --- | --- |
| `main.csv` | `9bb59777d1e6e390dd9107786ecd43dc76c3eeb1036e6d19095e0820d1e53c40` |
| `perfect.csv` | `3a17cdda8e2418366614da7e64528d6907d4e357b65c758fc0f8fb24481513ac` |
| `separable.csv` | `516853867515006b6f4d761fdc794a0ef74a714b9ff97904b00a458ea7a55648` |

`/tmp/a`, `/tmp/b`, and `examples/synthetic` share those hashes. `cmp` on each pair exited 0. `main.csv` is not claimed to have ECE 0.
