# zeai-triage (research preview)
Published by ZEAI as a **research preview**, with no SLA. It is for local research evaluation and should not be used to make production moderation decisions.

To send feedback, open a GitHub issue and choose a template. Do not paste real moderation text, content that identifies people or businesses, or scores or labels tied to real items.

## What it does
`zeai-triage` is a small command-line tool for teams that switch moderation models and need to re-tune them using their own labels:
- **Confidence calibration.** It fits an isotonic calibrator to a model's scores for one category.
- **Cost-based threshold selection.** It picks the decision threshold that minimises `FP × cost-fp + FN × cost-fn` on a held-out selection split, using costs you supply. This threshold is the basis for routing items to review.
- **Reports.** It writes plain JSON/CSV reports: metrics per threshold, and calibration curve points.
It runs **fully offline**. It makes no network calls, calls no model APIs, uploads nothing, and sends no telemetry. Your data never leaves your machine.
### What it does not do (deferred, not in this release)
- Notebooks, HTML or plot reports, or a website.
- Multi-model (cheap → expensive → human) routing simulation, or verified cost scheduling.
- Automatic old-vs-new model comparison or conversion of old thresholds. Comparing scores from a previous model is a separate run, and when two models' policy categories differ, results are not equivalent.
- Detecting duplicate or near-duplicate content. Group or deduplicate your data locally first; the tool only guarantees that splits are separated by `id`.
## Install
Requires Python 3.11 or newer. Installing dependencies needs the network; running the tool does not.
```bash
python -m pip install zeai-triage
zeai-triage --help
```
Package page: https://pypi.org/project/zeai-triage/

The wheel does not include `examples/`. To run the Quickstart commands below, which use `examples/synthetic/`, first clone this repository or download its `examples/` folder.
### Developer install
```bash
git clone https://github.com/zeai-ai/zeai-triage.git
cd zeai-triage
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
zeai-triage --help
```
Runtime dependencies are numpy (>=1.26.4, <3) and scikit-learn (>=1.5.2, <2). Development dependencies are pytest, pytest-socket and ruff.
## Quickstart (synthetic data)
All examples use the synthetic files in `examples/synthetic/`. Those files are in this repository, not in the installed wheel. Clone the repository (or download `examples/`) and run the commands from that checkout.
**evaluate**: compute metrics and calibration at a fixed threshold.
```bash
zeai-triage evaluate --input examples/synthetic/perfect.csv --score-column score --threshold 0.5 --bins 10 --out out/perfect
```
It prints `Wrote out/perfect`. Expected in `out/perfect/summary.json`: TP=16, FP=4, TN=16, FN=4; precision = recall = 0.8; FPR = 0.2; ECE ≤ 1e-12.
**select**: choose a threshold by cost (use on a selection set only).
```bash
zeai-triage select --input examples/synthetic/separable.csv --score-column score --cost-fp 1 --cost-fn 1 --grid-step 0.01 --out out/select
```
It prints `Wrote out/select`. Expected: selected threshold 0.50, with error cost 0.
`select` requires `--cost-fp`, `--cost-fn` and `--grid-step`, and takes the same table flags as `evaluate` except `--threshold`. The grid step must be in (0, 1]. The grid always includes 1, plus a pass-everything threshold of `1 + grid-step`. Costs must be non-negative and finite.
If several grid thresholds share the minimum cost, `select` still applies the same tie-break (lowest cost, then closest to 0.5, then the smaller threshold) and reports the tied thresholds. If the cost-optimal rule flags nothing or everything, or is close to doing so, the command writes a warning.
> **`select` metrics are in-sample.** `select` chooses the threshold and reports metrics on the same rows, so its precision, recall, FPR, FNR and error cost are optimistic and do not measure how the threshold will do on new data. Use `run` for an estimate on a held-out test split. Every `select` `summary.json` carries this line in `warnings`:
>
> `Metrics are in-sample: the threshold was selected and evaluated on the same data; expect optimistic estimates.`
>
> `select` writes three files: `calibration.csv`, `summary.json` and `thresholds.csv`. Its `calibration.csv` is also computed from all input rows, so it is in-sample in the same way as the metrics.
**run**: split the data, calibrate, select a threshold, and evaluate on the test split.
```bash
zeai-triage run --input examples/synthetic/main.csv --score-column score_new --split 0.4,0.3,0.3 --seed 20261109 --method isotonic --bins 10 --grid-step 0.01 --cost-fp 1 --cost-fn 1 --out out/demo
```
It prints `Wrote out/demo`. On `main.csv` the split is 400 / 300 / 300 rows.
`run` sorts rows by `id` (as strings) and makes a fixed-seed split stratified by label: 40% fit, 30% select, 30% test. `--seed` and `--method` are required, and `--method` must be `isotonic`. `--split` defaults to `0.4,0.3,0.3`; it must be three positive numbers that sum to 1, and each part must be non-empty and contain both classes. The calibrator is fit on the fit split only, thresholds are chosen on the select split only (separately for raw and calibrated scores), and the test split is only evaluated. `select` results on their own describe the selection set and are not a measure of generalisation.
Users deploy on **raw** model scores. The calibrated threshold is a cutoff on calibrated probabilities, so `run` also writes the matching raw-score cutoff: the smallest raw score whose isotonic-calibrated value is at least the calibrated threshold. sklearn interpolates linearly between isotonic knots and clips outside the fit range. Flagging raw scores at or above that cutoff matches flagging calibrated scores at or above the calibrated threshold.
`--stability-seeds` defaults to 20. `run` refits the split, calibrator, and thresholds for that many seeds, starting at `--seed`, and reports the range of chosen thresholds and test FPR/TPR. The operating point in the summary is still the one from `--seed`. Pass `--stability-seeds 0` to skip the check. The same `--seed` still gives byte-identical outputs.
### What you see on success
On success, `evaluate`, `select` and `run` each print exactly one line to stdout, `Wrote {out}`, where `{out}` is the `--out` value as you typed it. Results are in that directory.
`select` and `run` may also print `WARNING:` lines to stderr. Those lines repeat the diagnostic warnings stored in `summary.json`. Stdout stays the single `Wrote {out}` line.
## Input CSV format
UTF-8 CSV with a header row.
| Column | Required | Meaning |
|---|---|---|
| `id` | yes | Unique row identifier |
| `label` | yes | 0 or 1 (1 = violates the current policy) |
| score column, e.g. `score` or `score_new` | yes | Model score in [0, 1], chosen with `--score-column` |
| `score_perspective` | no | Optional old-model score, used only in a separate run |
| `text` | no | Ignored. Never processed, logged or written to outputs |
A score ≥ the threshold counts as positive.
## Output files
The tool writes these to the `--out` directory:
- `summary.json`: keys `schema_version` (`"1"`), `package_version`, `parameters`, `sample_count`, `metrics`, `warnings`. Every command also writes `metrics_score_kind`, `metrics_split`, and `metrics_note`, which say whether the top-level metrics are raw or calibrated and which rows they use. `evaluate` metrics are raw scores on all input rows. `select` also writes `selected_thresholds.raw`, `error_cost`, and `selection.raw` (tied thresholds, tie-break, and whether the choice flags nothing or everything). Its `parameters.threshold` is the chosen raw threshold, and its `warnings` always includes the in-sample line above. For `run`, `sample_count` is the number of all input rows (1000 for `main.csv`). `run` writes `deploy` before `metrics`. `deploy` is the raw-score operating point to apply to new rows: the raw-selected threshold, and the raw-score equivalent of the calibrated threshold, each with test-split metrics on raw scores. `metrics` and `parameters.threshold` remain the calibrated result on the test split only (300 rows in the example); `metrics_score_kind` is `calibrated` and `metrics_split` is `test`. `parameters.threshold_score_kind` is `calibrated` and `parameters.threshold_split` is `select`. `run` also writes `seed`, `split_counts`, `splits_disjoint`, `selected_thresholds.raw`, `selected_thresholds.calibrated`, `selected_thresholds.calibrated_raw_equivalent`, `selection`, `test_metrics.raw`, `test_metrics.calibrated`, `test_metrics.raw_equivalent_of_calibrated`, and `seed_stability` when the stability check is on.
- `thresholds.csv`: for `evaluate`, the columns `threshold,tp,fp,tn,fn,precision,recall,fpr,fnr`. `select` appends `model,score_kind,split,cost`. `run` appends `model,score_kind,split,cost,cost_split,raw_equivalent`. For `run` it holds three test-split rows: raw, calibrated, then the raw-score equivalent of the calibrated threshold. `cost` is still the objective on the select split; `cost_split` is `select`. The test-split threshold curve is not written.
- `calibration.csv`: columns `bin_left,bin_right,n,mean_score,positive_rate,ece_contribution` (the calibration curve points). For `run` it bins the calibrated test-split scores.
Values that don't apply are written as `null` (JSON) or an empty cell (CSV), with a warning, and never as NaN. Outputs never contain raw text, per-row ids or per-row scores.
**Existing output directories are not overwritten.** If the `--out` path already exists, the command refuses with `OUTPUT_EXISTS row=0 column=-` on stderr and exits 1. Pass `--overwrite` (available on `evaluate`, `select` and `run`) to rewrite an existing directory. An existing path that is not a directory is refused even with `--overwrite`.
### Metric definitions
- precision = TP/(TP+FP); recall = TP/(TP+FN); FPR = FP/(FP+TN); FNR = FN/(FN+TP).
- ECE uses 10 equal-width bins that are left-closed and right-open, with the last bin including 1.0. It is the sum over bins of (bin weight × |mean score − positive rate|), and empty bins contribute 0. A zero denominator gives `null` plus a warning.
## Exit codes and errors
| Exit code | Meaning |
|---|---|
| 0 | Success (valid data) |
| 2 | Invalid input or flags: `EMPTY_FILE`, `HEADER_ONLY`, `MISSING_COLUMN`, `DUPLICATE_ID`, `BAD_LABEL` (label not 0 or 1), `NON_NUMERIC`, `NAN_SCORE`, `INF_SCORE`, `SCORE_OUT_OF_RANGE`, `BAD_THRESHOLD`, `BAD_BINS`, `NEGATIVE_COST` (negative or non-finite cost), `BAD_SPLIT`, `SINGLE_CLASS`, `BAD_SEED` (negative seed, or negative `--stability-seeds`), `BAD_METHOD` (`--method` is not `isotonic`) |
| 1 | Output path already exists (`OUTPUT_EXISTS`) |
Errors are one line in the form `{CODE} row={n} column={name}`, for example `OUTPUT_EXISTS row=0 column=-`, `BAD_LABEL row=2 column=label`, or `NEGATIVE_COST` with column `cost-fp` or `cost-fn`. They never echo `text`. Checks run in this order: flags first, then the output path (an existing `--out` path without `--overwrite` gives `OUTPUT_EXISTS`, exit 1), then the CSV data. The error codes are the ones listed in the table above.
## Reproducibility
- The fixtures are generated with a fixed seed and are byte-identical every time:
  ```bash
  python scripts/generate_fixtures.py --seed 20261109 --out examples/synthetic
  ```
  `main.csv` has 1000 rows with `numpy.default_rng(20261109)`: p ~ Uniform(0.05, 0.95), label ~ Bernoulli(p), `score_new` = p², `score_perspective` = p, ids `s0000`–`s0999`. `perfect.csv` and `separable.csv` are fixed hand-checkable cases.
- The same seed in a locked environment gives byte-identical `summary.json`, `thresholds.csv` and `calibration.csv`, even with a different `--out`. No output field is non-deterministic. Across environments, the tolerance is 1e-8. On random data ECE is not guaranteed to be 0. A different seed can still choose a different threshold; `run` reports that with the seed-stability check.
### Warnings `select` and `run` may emit
These go to `summary.json` `warnings` and, for `select` and `run`, to stderr:
- Cost-optimal rule flags nothing or everything, or is near that (TPR and FPR both at most 5%, or both at least 95%).
- Several grid thresholds share the minimum cost. The tie-break is lowest cost, then closest to 0.5, then the smaller threshold.
- The chosen threshold sits on a tied score value, or in a gap between two observed scores.
- `run` only: the calibrated threshold and the raw-score cutoff it maps to.
- `run` only: the test split is small (fewer than 1000 rows, or fewer than 100 rows of either class).
- `run` only: across the seed-stability probes, chosen thresholds change or test FPR/TPR move by at least 10 percentage points.
- Tests run with the network blocked:
  ```bash
  pytest -q --disable-socket
  ruff check .
  ```
## License
Released under the Apache License 2.0; see `LICENSE`. Licenses of third-party dependencies are listed in `THIRD_PARTY_NOTICES`.
