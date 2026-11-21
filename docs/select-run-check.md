# select and run check

Local commits only. `git remote -v` is empty. Nothing was pushed.

## Commits

| Step | Hash | Description |
| --- | --- | --- |
| 1 | `0133dbfb2fdf3ff36f980ae96765f0f4363aa993` | Select a threshold from the cost grid. |
| 2 | `6d9db0cb87742f3d87c27bc04f490d7795ac818c` | Add the select command for one cost threshold. |
| 3 | `b06f57ab44e0a4a10c89c4773d986498934bc400` | Add a seeded stratified split and isotonic fit. |
| 4 | `44e896bb7b4d124e43517e659f01b8c1a93da7ed` | Add run and a one-line success message. |
| 5 | this file | Record the acceptance commands and the open decisions. |

## Tests

`ruff check .` exited 0. `pytest -q --disable-socket` exited 0: 61 passed.

## Commands

Each of these exited 0 and printed one stdout line.

```
zeai-triage evaluate --input examples/synthetic/perfect.csv --score-column score --threshold 0.5 --bins 10 --out out/perfect
```

`Wrote out/perfect`

```
zeai-triage select --input examples/synthetic/separable.csv --score-column score --cost-fp 1 --cost-fn 1 --grid-step 0.01 --out out/select
```

`Wrote out/select`

```
zeai-triage run --input examples/synthetic/main.csv --score-column score_new --split 0.4,0.3,0.3 --seed 20261109 --method isotonic --bins 10 --grid-step 0.01 --cost-fp 1 --cost-fn 1 --out out/demo
```

`Wrote out/demo`

## Overwrite

`--overwrite` exists on evaluate, select, and run. If the output path already exists and the flag is absent, stderr is `OUTPUT_EXISTS row=0 column=-` and the exit code is 1. The same line and exit code are used when the path exists and is not a directory, even with `--overwrite`.

## Non-deterministic fields

None. Two `run` invocations with the same seed and different `--out` wrote byte-identical `summary.json`, `thresholds.csv`, and `calibration.csv`. No field was excluded.

## SPEC-OPEN

- Grid step must be finite and in `(0, 1]`. 1 is included even when it is not a multiple of the step. The pass-everything sentinel is `1 + grid-step`.
- A negative or non-finite cost raises `NEGATIVE_COST` with column `cost-fp` or `cost-fn`.
- `select` uses evaluate's table flags except `--threshold`, and adds required `--cost-fp`, `--cost-fn`, and `--grid-step`.
- Flag checks run before the CSV read.
- `select` reports metrics on the same rows used to choose the threshold.
- Evaluate's `thresholds.csv` keeps its original nine columns. `select` and `run` append `model`, `score_kind`, `split`, and `cost`.
- `select` cells are `none`, `raw`, `all`, and the error cost. Its summary adds `selected_thresholds.raw` and `error_cost`. `parameters.threshold` is that choice.
- Extra summary keys are omitted for evaluate.
- `--split` defaults to `0.4,0.3,0.3`. `--seed` and `--method` are required. `--method` must be `isotonic`.
- Ids are sorted as strings before the split. Both sklearn splits use that same seed.
- Isotonic regression uses `increasing=True`, `y_min=0`, `y_max=1`, and `out_of_bounds="clip"`. Predictions are clipped to `[0, 1]`.
- `SINGLE_CLASS` and `BAD_SPLIT` use evaluate's one-line error. The code is the explanation. `--split` must be three positive floats summing to 1 within `1e-6`. A negative seed raises `BAD_SEED`. Each part must be non-empty and contain both classes.
- `run` summary `metrics` and `parameters.threshold` are the calibrated test result. `calibration.csv` bins calibrated test scores. `thresholds.csv` has two test-split rows, raw then calibrated. `cost` is the select-split objective. The test curve is not written.
- Success stdout is exactly `Wrote {out}`, using the `--out` argument unchanged.
