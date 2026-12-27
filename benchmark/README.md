# OMLE Latency Benchmark

End-to-end benchmark: train a model, convert it to OMLE protobuf and to ONNX,
then compare predictions and latency across three engines: the native
framework (XGBoost, LightGBM or scikit-learn), ONNX Runtime and OMLE.

## Quick start

Run from `benchmark/`. The scripts use the installed packages, except where a
local copy is there: sibling omle and omle-convert checkouts come ahead of the
installed omle and omle-convert, and a runtime built from this repository
(step 2) ahead of the installed omle-runtime. `run_benchmark.py` prints which
runtime it loaded. The figures below were measured with the local sources,
which include runtime and converter changes not yet released.

```bash
# 1. Install Python deps. Use the requirements file rather than a hand-written
#    list: a missing package does not fail the run, it silently drops a column
#    from the comparison (no onnxruntime means no ORT numbers).
python3 -m pip install -r requirements.txt

# 2. Optional: build the runtime from this repository (CMake, a C++17
#    compiler) to measure this checkout's changes rather than the release.
python3 -m pip install ../python

# 3. Train and convert every model  ~4 minutes. MNIST downloads ~170 MB from
#    OpenML on the first run.
python3 train_models.py

# Or train only some frameworks:
python3 train_models.py --frameworks xgboost lgbm
python3 train_models.py --frameworks rf linear

# 4. Run the full benchmark  ~10 minutes (Apple M3 Pro)
python3 run_benchmark.py

# Or a quick subset:
python3 run_benchmark.py --frameworks xgboost rf \
                         --tasks regression binary --sizes small medium \
                         --batch-sizes 1 10 100 1000
```

Each measurement stops after about a second (`--time-budget`), and after at
least five timed calls. Small batches still run every one of `--reps` calls; a
10 000-row batch on a large model, at 100–400 ms a call, runs a handful. A
fixed 20 warmup + 200 timed calls made those cost over a minute each, and the
full run took more than an hour.

## Models

| Task | Dataset | Features | Samples | Classes |
|------|---------|----------|---------|---------|
| Regression | California Housing (sklearn) | 8 | 20 640 | — |
| Binary | Breast Cancer Wisconsin (sklearn) | 30 | 569 | 2 |
| Multiclass | Digits / MNIST-tiny (sklearn) | 64 | 1 797 | 10 |
| MNIST | MNIST-784 (OpenML) | **784** | **70 000** | 10 |
| Adult | Adult Census Income (OpenML) | 14 (6 numeric, 8 categorical) | 45 222 | 2 |

Five frameworks, 80/20 train/test split, seed 42:

| Framework | Model | Sizes | Tasks |
|-----------|-------|-------|-------|
| `xgboost` | `XGBRegressor` / `XGBClassifier` | small, medium, large | regression, binary, multiclass, MNIST |
| `lgbm` | `LGBMRegressor` / `LGBMClassifier` | small, medium, large | regression, binary, multiclass, MNIST |
| `rf` | scikit-learn `RandomForestRegressor` / `RandomForestClassifier` | small, medium, large | regression, binary, multiclass |
| `linear` | scikit-learn `StandardScaler` + `Ridge` / `LogisticRegression` | small only | regression, binary, multiclass |
| adult pipeline | scikit-learn `ColumnTransformer(StandardScaler, OneHotEncoder)` + `RandomForestClassifier` | small, medium, large | adult |

| Size | Boosted trees | Max depth | MNIST | Random forest |
|------|--------------:|----------:|------:|--------------:|
| small | 100 | 4 (mc: 3) | 50, depth 3 | 100 trees, depth 8 |
| medium | 500 | 6 (mc: 4) | 100, depth 4 | 300 trees, depth 12 |
| large | 1 000 | 8 (mc: 5) | 200, depth 5 | 500 trees, depth 16 |

MNIST uses fewer estimators because its 56k-row training set is 40× larger than
Digits, making each boosting round proportionally more expensive. MNIST `large`
is not run (see *Footprint*), and the scikit-learn models skip MNIST: a deep
forest over 784 features takes minutes to train, and the boosted models already
cover the wide-input case. A linear model has no size to scale; it is there to
measure per-call overhead, where the computation itself is negligible.

## Correctness

OMLE and ORT predictions are both verified against the native framework before
benchmarking, on the full test set. Tolerance: absolute error ≤ 1e-4 (5e-2 for
the adult pipeline, explained below). Every model passes for both engines.

A converter that produces a fast but inaccurate model should not be able to
hide behind a good latency number, so both engines are checked on every task
and size. The comparison is made in float32 (each side's output is cast to
float32 first), so errors below about 1e-7 relative are rounding of the
comparison itself.

| Model | OMLE | ORT |
|-------|-----:|----:|
| xgb/regression | 0.00e+00 (all sizes) | 2.86e-06 – 1.67e-05 |
| xgb/binary | 5.96e-08 – 1.19e-07 | 1.19e-07 – 3.58e-07 |
| xgb/multiclass | 2.38e-07 (all sizes) | 2.38e-07 – 2.98e-07 |
| xgb/mnist | 3.58e-07 | 3.58e-07 |
| lgbm/regression | 0.00e+00 | 3.34e-06 – 1.19e-05 |
| lgbm/binary | 0.00e+00 | 1.19e-07 – 6.56e-07 |
| lgbm/multiclass | 0.00e+00 | 2.98e-07 – 1.19e-06 |
| lgbm/mnist | 0.00e+00 | 3.58e-07 – 5.36e-07 |
| sklearn-rf/regression | 0.00e+00 | 1.91e-06 – 1.26e-05 |
| sklearn-rf/binary | 0.00e+00 | 6.56e-07 – 5.78e-06 |
| sklearn-rf/multiclass | 0.00e+00 | 6.56e-07 – 5.78e-06 |
| sklearn-linear/regression | 1.91e-06 | 9.54e-07 |
| sklearn-linear/binary | 1.19e-07 | 1.19e-07 |
| sklearn-linear/multiclass | 6.41e-07 | 2.38e-07 |
| adult pipeline | 9.89e-03 – 1.99e-02 | 9.89e-03 – 1.99e-02 |

OMLE is bit-exact on every LightGBM model and every scikit-learn random forest,
and on XGBoost regression; the XGBoost classifiers differ by float32 rounding in
the sigmoid or softmax, which XGBoost itself computes in float32. ORT stays
within 2e-5 everywhere. Earlier revisions of this file reported the LightGBM
regression `.onnx` export drifting to 7e-2 – 9e-2 as the forest grew; with
onnxmltools 1.17 that is gone (7.15e-06 at 500 trees, 1.19e-05 at 1000).

### Adult pipeline

Tolerance here is 5e-2 rather than 1e-4 because the error is not rounding but
routing, and OMLE and ORT agree with each other to three significant figures
(1.80e-02, 9.89e-03 and 1.99e-02 for small, medium and large). The model
declares its six numeric columns as `FLOAT32`, as the training data is, so a
value is rounded at the boundary before any scaling, while scikit-learn's
`StandardScaler` carries it in float64. That is enough for a sample sitting on
a split threshold to go down the other branch of one tree; one tree changing its
leaf moves the averaged probability by a fraction of 1/n_trees, which is why the
error stays near 1e-2 rather than growing with the forest.

## Benchmark paths

| Label | What it times |
|-------|--------------|
| `xgb-sklearn` | `XGBRegressor/Classifier.predict(X_np)` — standard sklearn interface |
| `xgb-booster` | `booster.inplace_predict(X_np)` — lowest-level XGBoost native path |
| `lgb-sklearn` | `LGBMRegressor/Classifier.predict(X_np)` — standard sklearn interface |
| `lgb-booster` | `booster.predict(X_np)` — lowest-level LightGBM native path |
| `sklearn` | scikit-learn's `predict` / `predict_proba` — its only path, so the booster column repeats it |
| `ort-session` | `InferenceSession.run(...)` — ONNX Runtime on the `.onnx` export of the same model. For the adult pipeline the timed call includes building its per-column arrays from the DataFrame, as OMLE's and scikit-learn's include reading it |
| `omle-model` | `model.predict(X)` — stateless, allocates a session per call |
| `omle-session` | `session.predict(X)` — persistent session, reused across calls |

## Benchmark matrix results

Speedup over the faster of the native paths, so `>1` means faster than the
framework's own predictor. Apple M3 Pro, `min` latency, `small` models,
**every engine pinned to one thread** (`--threads 1`; numpy's BLAS included,
through `threadpoolctl`). Bold marks the faster of ORT and OMLE. Cells whose
calls take well under 100 µs — the linear models at large batches — vary by
up to 3x between runs; the boosted and forest figures repeat to within 10%.

**XGBoost** — ORT / OMLE

| Batch | regression | binary | multiclass | mnist |
|------:|-----------:|-----------:|-----------:|-----------:|
| 1 | 12.56x / **27.86x** | 9.50x / **20.46x** | 6.48x / **16.47x** | 7.22x / **16.39x** |
| 10 | 5.00x / **9.95x** | 3.94x / **10.00x** | 1.36x / **4.36x** | 1.86x / **4.46x** |
| 100 | 0.98x / **2.61x** | 0.87x / **2.92x** | 0.31x / **1.71x** | 0.39x / **2.06x** |
| 1 000 | 0.32x / **1.48x** | 0.53x / **1.65x** | 0.24x / **1.18x** | 0.28x / **1.47x** |
| 10 000 | 0.26x / **1.38x** | 0.50x / **1.39x** | 0.23x / **1.09x** | 0.27x / **1.56x** |

**LightGBM** — ORT / OMLE

| Batch | regression | binary | multiclass | mnist |
|------:|-----------:|-----------:|-----------:|-----------:|
| 1 | 4.12x / **7.03x** | 2.97x / **6.41x** | 2.01x / **3.97x** | 2.23x / **4.20x** |
| 10 | 2.99x / **4.55x** | 1.21x / **4.46x** | 1.18x / **3.39x** | 1.30x / **3.22x** |
| 100 | 2.03x / **3.66x** | 1.34x / **3.63x** | 0.78x / **3.72x** | 0.77x / **3.13x** |
| 1 000 | 0.86x / **3.58x** | 1.43x / **3.38x** | 0.70x / **3.79x** | 0.67x / **3.00x** |
| 10 000 | 0.75x / **3.59x** | 1.55x / **3.44x** | 0.69x / **3.72x** | 0.66x / **2.59x** |

**scikit-learn random forest** — ORT / OMLE

| Batch | regression | binary | multiclass |
|------:|-----------:|-----------:|-----------:|
| 1 | 655.28x / **1050.40x** | 603.44x / **930.56x** | 419.16x / **596.10x** |
| 10 | 176.76x / **179.61x** | 203.88x / **258.24x** | 90.09x / **128.89x** |
| 100 | 13.48x / **34.65x** | 25.54x / **36.57x** | 8.34x / **23.60x** |
| 1 000 | 2.02x / **9.41x** | 4.01x / **4.24x** | 1.36x / **4.56x** |
| 10 000 | 1.01x / **5.12x** | 1.22x / **1.34x** | 0.39x / **1.31x** |

**scikit-learn linear** (StandardScaler + Ridge / LogisticRegression) — ORT / OMLE

| Batch | regression | binary | multiclass |
|------:|-----------:|-----------:|-----------:|
| 1 | 40.92x / **73.44x** | 37.61x / **69.36x** | 35.31x / **61.13x** |
| 10 | 39.28x / **62.84x** | 33.31x / **59.08x** | 27.73x / **39.72x** |
| 100 | 29.86x / **47.78x** | 16.43x / **24.26x** | 9.68x / **10.75x** |
| 1 000 | 9.24x / **15.69x** | 3.14x / **5.48x** | 1.98x / **2.36x** |
| 10 000 | 2.25x / **5.03x** | 0.98x / **2.36x** | 0.99x / **1.18x** |

**Adult pipeline** (every engine from the same DataFrame) — ORT / OMLE

| Batch | ORT / OMLE |
|------:|-----------:|
| 1 | 20.33x / **131.39x** |
| 10 | 18.32x / **92.09x** |
| 100 | 12.86x / **31.51x** |
| 1 000 | 3.24x / **6.15x** |
| 10 000 | 1.57x / **2.62x** |

**Adult pipeline, engine only** — both engines on inputs prepared outside the timed call

| Batch | small: ORT / OMLE | medium: ORT / OMLE | large: ORT / OMLE |
|------:|---:|---:|---:|
| 1 | 15.6 µs / **10.2 µs** | 22.7 µs / **16.5 µs** | 36.9 µs / **26.9 µs** |
| 10 | 25.7 µs / **21.0 µs** | **59.2 µs** † / 67.3 µs | 192.9 µs / **149.8 µs** |
| 100 | 126.5 µs / **101.4 µs** | 919.5 µs / **371.2 µs** | 2.56 ms / **909.0 µs** |
| 1 000 | 1.67 ms / **858.1 µs** | 10.26 ms / **3.81 ms** | 26.61 ms / **11.94 ms** |
| 10 000 | 18.09 ms / **10.01 ms** | 103.18 ms / **39.35 ms** | 266.32 ms / **122.70 ms** |

† ORT faster: medium at batch 10. A batch size that is not a multiple of eight leaves rows outside OMLE's eight-row groups, and those go through the forest one row at a time, at about twice the cost per row. Measured on its own the gap is about 2%; within a full run it reads larger, as cells this small vary by more than that between runs.

At batch 10 000 the picture holds across sizes: OMLE is 1.09–1.59x ahead of
XGBoost and 2.59–7.27x ahead of LightGBM at every size, and the LightGBM lead
grows with the forest (6.97x at medium and 7.27x at large on regression). On the
scikit-learn random forest it is 5.00–5.52x ahead on regression at every size,
0.97–1.34x on binary, and 1.31x, 0.85x and 0.92x on multiclass at small, medium
and large. On the adult pipeline it is 2.34–2.97x ahead at every size.

## ONNX Runtime

ORT executes the `.onnx` export of the same trained model, so the comparison is
engine-versus-engine on identical maths.

OMLE is ahead of ORT in all but one of the 185 cells of the full run (every
model and size, five batch sizes each): the large binary random forest at batch
1, by 0.3 µs of 7, which is within run-to-run noise. On the boosted models it is
ahead at every batch size, by 2.2–5.8x at batch 10 000 and by 1.6–2.3x at batch
1 on MNIST, where ORT used to lead. ORT is a latency engine there: it beats the
native frameworks at small batches and falls to 0.23–0.75x of them at 10 000,
except on `lgbm/binary`, where it stays 1.55x ahead.

The ten-class linear model, where ORT used to lead at large batches, is now
OMLE's too (1.19x at batch 10 000), although the skl2onnx export runs it in
float32 throughout while OMLE computes in float64, as scikit-learn does. What
had been behind was memory, not arithmetic: each call allocated fresh 5 MB
tensors, and the system allocator returns large blocks to the OS on free, so
every call paid page faults again on first write. The runtime now keeps a few
large freed buffers per thread for reuse (blocks of 256 KB and up, at most 32
MB per thread).

On the adult pipeline every engine starts from the same DataFrame, and OMLE is
ahead at every batch size and model size: 2.5–6.5x at batch 1 to 100, 1.7–2.7x
at 1 000 and 10 000. Building ORT's per-column arrays from the DataFrame,
`astype(str)` on each string column included, costs ORT about 190 µs a call,
more than the inference at batch 1. With both engines given their inputs
already prepared (the engine-only table), OMLE is ahead at every batch size and
model size, by up to 2.8x, except the medium model at batch 10 (marked † in
the table). An earlier
revision of this file timed ORT on prepared arrays and OMLE from the DataFrame,
which charged OMLE alone for the pandas conversion and showed ORT ahead up to
batch 100.

## Footprint

Serialised size and the resident-memory cost of loading a session, for every
model in the suite. Bold marks the smaller of the two engines. `.omle` is
compared against the framework's own file (`.json` for XGBoost, `.txt` for
LightGBM, a joblib `.pkl` for scikit-learn).

| Model | native | `.onnx` | `.omle` | ORT RSS | OMLE RSS |
|-------|-------:|--------:|--------:|--------:|--------:|
| xgb/regression/small | 192 KB | 92 KB | **57 KB** | **0.0 MB** | 0.1 MB |
| xgb/regression/medium | 3.1 MB | 1.8 MB | **1.0 MB** | **0.0 MB** | 3.8 MB |
| xgb/regression/large | 18.9 MB | 11.6 MB | **6.7 MB** | 73.6 MB | **34.5 MB** |
| xgb/binary/small | 94 KB | 32 KB | **26 KB** | 0.0 MB | 0.0 MB |
| xgb/binary/medium | 300 KB | 68 KB | **67 KB** | 0.0 MB | 0.0 MB |
| xgb/binary/large | 598 KB | 135 KB | **130 KB** | **0.0 MB** | 0.5 MB |
| xgb/multiclass/small | 981 KB | 365 KB | **254 KB** | 1.8 MB | **0.2 MB** |
| xgb/multiclass/medium | 3.1 MB | 832 KB | **720 KB** | **0.5 MB** | 3.9 MB |
| xgb/multiclass/large | 6.4 MB | 1.7 MB | **1.4 MB** | **4.5 MB** | 8.7 MB |
| xgb/mnist/small | 592 KB | 240 KB | **213 KB** | **0.0 MB** | 0.1 MB |
| xgb/mnist/medium | 2.0 MB | 957 KB | **626 KB** | 2.9 MB | **2.1 MB** |
| xgb/mnist/large | — | — | — | — | — |
| lgbm/regression/small | 147 KB | 105 KB | **73 KB** | 0.1 MB | **0.0 MB** |
| lgbm/regression/medium | 1.7 MB | 1.3 MB | **883 KB** | 5.0 MB | **3.3 MB** |
| lgbm/regression/large | 6.3 MB | 5.3 MB | **3.5 MB** | **5.5 MB** | 20.5 MB |
| lgbm/binary/small | 125 KB | 70 KB | **53 KB** | 0.1 MB | **0.0 MB** |
| lgbm/binary/medium | 419 KB | 214 KB | **162 KB** | 0.5 MB | **0.3 MB** |
| lgbm/binary/large | 932 KB | 502 KB | **360 KB** | 3.5 MB | **1.6 MB** |
| lgbm/multiclass/small | 958 KB | 533 KB | **383 KB** | **2.6 MB** | 2.8 MB |
| lgbm/multiclass/medium | 2.7 MB | 1.2 MB | **1013 KB** | **5.3 MB** | 6.2 MB |
| lgbm/multiclass/large | 6.1 MB | 3.0 MB | **2.3 MB** | 23.1 MB | **14.5 MB** |
| lgbm/mnist/small | 520 KB | 280 KB | **256 KB** | 0.7 MB | **0.5 MB** |
| lgbm/mnist/medium | 1.8 MB | 1.1 MB | **802 KB** | 7.2 MB | **3.9 MB** |
| lgbm/mnist/large | — | — | — | — | — |
| sklearn-rf/regression/small | 3.2 MB | 1.7 MB | **958 KB** | 8.5 MB | **7.6 MB** |
| sklearn-rf/regression/medium | 69.8 MB | 38.5 MB | **20.8 MB** | 515.0 MB | **129.0 MB** |
| sklearn-rf/regression/large | 347.0 MB | 193.1 MB | **103.6 MB** | **844.5 MB** | 941.9 MB |
| sklearn-rf/binary/small | 317 KB | 127 KB | **80 KB** | 2.0 MB | **0.6 MB** |
| sklearn-rf/binary/medium | 953 KB | 391 KB | **234 KB** | 2.3 MB | **1.8 MB** |
| sklearn-rf/binary/large | 1.5 MB | 654 KB | **387 KB** | 5.3 MB | **2.1 MB** |
| sklearn-rf/multiclass/small | 3.0 MB | 1.8 MB | **1.1 MB** | 23.6 MB | **6.1 MB** |
| sklearn-rf/multiclass/medium | 14.0 MB | 9.0 MB | **5.3 MB** | 102.7 MB | **24.2 MB** |
| sklearn-rf/multiclass/large | 23.8 MB | 15.6 MB | **9.0 MB** | 203.1 MB | **32.6 MB** |
| sklearn-linear/regression | 1 KB | **0 KB** | 2 KB | 0.0 MB | 0.0 MB |
| sklearn-linear/binary | 2 KB | **1 KB** | 5 KB | 0.0 MB | 0.0 MB |
| sklearn-linear/multiclass | 5 KB | **4 KB** | 13 KB | 0.0 MB | 0.0 MB |
| adult/small | 282 KB | 111 KB | **86 KB** | 8.5 MB | **1.3 MB** |
| adult/medium | 4.0 MB | 1.8 MB | **1.0 MB** | 6.8 MB | **6.5 MB** |
| adult/large | 20.9 MB | 10.0 MB | **5.8 MB** | 102.1 MB | **36.8 MB** |

**On disk `.omle` is the smaller file for 34 of the 37 models**, by up to 1.9x
against the equivalent `.onnx`. The three exceptions are the linear models,
where a few KB of schema and verification data outweigh a handful of
coefficients. The random forest classifiers store each leaf's class distribution
as one vector, so a ten-class forest is 1.7–1.8x smaller than its `.onnx`; it
used to be written as one copy of every tree per class, which made the Digits
forests 2.2–2.4x the `.onnx` and larger than the pickle.

**Memory is not a clean win, and below roughly 3 MB the deltas are allocator
noise** that should not be read as a ranking at all; even larger figures move by
tens of MB between runs. The differences that keep their direction are on the
larger models: OMLE holds 2–4x less on `xgb/regression/large` (34.5 against
73.6 MB), on the adult pipeline (36.8 against 102.1 at large) and on the medium
random forest regressor (129 against 515), and 6x less on the large Digits
forest (32.6 against 203.1). The largest random forest regressor costs both
engines most of a GB. These are load-time deltas; at inference OMLE also keeps
up to 32 MB of freed buffers per thread for reuse.

MNIST `large` is absent from both boosting frameworks: those two models exhaust
memory on this machine, and the run was scoped to `small` and `medium` rather
than reporting figures taken under swap pressure.

## Threading

Neither XGBoost nor LightGBM defaults to single-threaded prediction, and neither
does scikit-learn's `RandomForestClassifier` — leave `n_jobs`/`num_threads`
unset and all three use every core. OMLE defaults to one. `--threads` sets the
budget for every engine, native and ORT included, and caps numpy's BLAS too:

```bash
python run_benchmark.py --threads 1    # one core each: compares the kernels
python run_benchmark.py --threads 11   # eleven cores each: compares deployments
```

Separating the two effects on `lgbm/regression medium`, batch 10 000, 11 cores
available:

| | native | OMLE | OMLE advantage |
|---|-------:|-----:|---------------:|
| 1 thread each | 171.06 ms | 24.28 ms | **7.05x** |
| all cores each | 25.97 ms | 3.27 ms | **7.94x** |
| 1 thread OMLE vs all-core native | 25.97 ms | 24.28 ms | 1.07x |

The last row is the comparison you get when only the native side is left on its
default thread count, and it is the only one of the three that looks like a tie.
Thread scaling is close on both sides — 6.59x native against 7.43x OMLE on 5
performance plus 6 efficiency cores — so a matched comparison holds its ratio at
either thread count.

### min_parallel_rows

OMLE splits a batch across threads only when it has at least
`n_threads * min_parallel_rows` rows, with `min_parallel_rows` defaulting to 64.
Because the threshold scales with the thread count, asking for more threads
raises the batch size at which any of them are used — at 11 threads nothing below
704 rows is parallelised at all (`lgbm/regression medium`):

| Batch | 1 thread | 11 threads, default 64 | 11 threads, tuned |
|------:|---------:|-----------------------:|------------------:|
| 100 | 0.250 ms | 0.250 ms | **0.091 ms** (mpr=8) |
| 200 | 0.484 ms | 0.484 ms | **0.124 ms** (mpr=16) |
| 500 | 1.211 ms | 1.210 ms | **0.235 ms** (mpr=8) |
| 1 000 | 2.412 ms | **0.390 ms** | 0.392 ms (mpr=32) |

So batches of 100–500 leave a 2.7–5.1x speedup unclaimed on the default. No
setting down to `mpr=8` was slower than the default at any batch size measured,
which suggests 64 rows per thread is a more conservative floor than the dispatch
cost warrants. `--min-parallel-rows` exposes it for measurement; the library
default in `runtime.h` is unchanged.

## Key findings (Apple M3 Pro)

**Per-call overhead dominates small batches.** At batch 1, with every engine on
one thread, OMLE is 16–28x faster than XGBoost and 4.0–7.0x faster than
LightGBM on the three small tasks, and 61–73x faster than scikit-learn's linear
models. The gap is wider against XGBoost than LightGBM because XGBoost's native
path constructs a `DMatrix` per call, while LightGBM's booster takes numpy
directly. scikit-learn's per-call cost is larger still — input validation and
estimator dispatch run on every call — which is why both ORT and OMLE are tens
to hundreds of times faster than it at batch 1. Three changes cut OMLE's own
per-call cost: the input features (one per column, 784 on MNIST) are grouped
once at load rather than on every call, which was 4.7 µs of an 8 µs MNIST call;
rows outside a full group of eight walk eight trees at a time instead of one
tree after another; and `Session.predict` passes a plain array straight to the
runtime.

**The boosted models have no crossover.** OMLE stays ahead of XGBoost and
LightGBM at every batch size and every size of model, bottoming out at 1.09x
(`xgboost/multiclass`, batch 10 000) and holding 2.6–7.3x across LightGBM at
10 000. MNIST, the widest input at 784 features, is 1.56x on XGBoost and 2.59x
on LightGBM at batch 10 000, where an earlier revision measured 0.68x on
XGBoost.

**Random forests: as fast as the boosted models once they are walked once.** The
regressor is 5.0–5.5x faster than scikit-learn at batch 10 000 at every size
(it was 1.3–1.6x) and 510–1 050x faster at batch 1. The classifiers are 1.0–1.3x
faster at 10 000 on the small and binary models, and within 15% of scikit-learn
on the medium and large ten-class ones, where adding a ten-wide float64
probability vector per tree and row dominates. An earlier revision of this file
measured the classifiers at 0.10–0.59x: a classifier's leaves hold one
probability per class, and the runtime walked such a tree once per class while
the converter wrote a ten-class forest as ten copies of every tree. Each tree is
now walked once per row, eight rows (or, for a row on its own, eight trees) at a
time, and a forest too large to stay in cache (the regressors run to 100 MB)
takes rows in L2-sized blocks so that each tree serves thousands of rows per
load. The binary random forest inside the adult pipeline gains the same way.

**Linear models are all overhead.** A dot product on 8–64 features costs
nothing, so the timings measure what each engine does around it. OMLE is 5.0x,
2.4x and 1.2x faster than scikit-learn at batch 10 000 on regression, binary
and ten-class multiclass. Four runtime changes made the difference: large
buffers are reused across calls instead of page-faulting afresh (a fifth of a
10 000-row call), a model node reads its input in place instead of copying it
(every model node used to copy its whole input on every call), a multi-output
linear model takes four rows and two outputs at a time, and a StandardScaler
makes one branch-free pass instead of copying and then scaling.

**The adult pipeline is the widest margin over native.** The native path re-runs
the whole `ColumnTransformer` on every call, so OMLE is 131–472x faster at batch
1 and 2.3–3.0x at batch 10 000, where it used to be behind (0.50–0.78x) before
its binary random forest took the vector-leaf fast path. OMLE's Python binding
reads the DataFrame's columns straight from pandas' blocks, Arrow-backed string
columns included; building a pandas Series per column made the batch-1 call 3x
slower under pandas 3.

The practical read: OMLE is the better choice for latency-sensitive serving of
one row or a few, and for bulk scoring at matched thread counts, for boosted
models, random forests, linear models and mixed-type pipelines alike. In this
suite ORT is not ahead anywhere outside run-to-run noise.

Measured with Python 3.11.9, XGBoost 3.2.0, LightGBM 4.7.0, scikit-learn 1.9.1,
ONNX Runtime 1.32.0, onnxmltools 1.17.0, skl2onnx 1.21.0, numpy 2.4.6 and
pandas 3.1.2.

## Model configs

LightGBM is configured to match XGBoost tree complexity via `num_leaves ≈ 2^max_depth`:

| Size | XGBoost | LightGBM | Random forest |
|------|---------|----------|---------------|
| small | 100 trees, depth 4 | 100 trees, depth 4, 16 leaves | 100 trees, depth 8 |
| medium | 500 trees, depth 6 | 500 trees, depth 6, 64 leaves | 300 trees, depth 12 |
| large | 1 000 trees, depth 8 | 1 000 trees, depth 8, 256 leaves | 500 trees, depth 16 |

The boosted models use `subsample=0.8`, `colsample_bytree=0.8`,
`random_state=42` and the same 80/20 train/test split. The random forests are
grown deeper than the boosted trees, as random forests are: each tree fits the
data alone rather than correcting the others. The linear models are `Ridge(alpha=1.0)`
and `LogisticRegression(max_iter=2000)` after a `StandardScaler`.

## Files

```
benchmark/
├── train_models.py      # train every framework, convert, save to models/
├── run_benchmark.py     # load, verify correctness, benchmark
├── gen_readme_tables.py # rewrite the README result tables from a run's CSV
├── models/              # auto-created (gitignored)
│   ├── {task}_{size}.omle            # XGBoost → OMLE protobuf
│   ├── {task}_{size}_xgb.json      # XGBoost booster (JSON)
│   ├── {task}_{size}_xgb.pkl       # XGBoost sklearn wrapper (joblib)
│   ├── {task}_{size}_lgb.omle        # LightGBM → OMLE protobuf
│   ├── {task}_{size}_lgb.txt       # LightGBM native text model
│   ├── {task}_{size}_lgb.pkl       # LightGBM sklearn wrapper (joblib)
│   ├── {task}_{size}_rf.{omle,onnx,pkl}       # scikit-learn random forest
│   ├── {task}_small_linear.{omle,onnx,pkl}    # scikit-learn linear pipeline
│   ├── {task}_{size}_X_test.npy    # float32 test features (shared)
│   └── {task}_{size}_y_test.npy    # ground truth (shared)
└── results/results_*.csv  # timing output (auto-saved, includes framework column)
```

## CLI reference

### train_models.py

```
python3 train_models.py [--frameworks xgboost lgbm rf linear]
                        [--tasks regression binary multiclass mnist adult]
                        [--sizes small medium large]
                        [--force]
```

Note: `--tasks mnist` downloads ~170 MB from OpenML on first run (cached afterward).

### run_benchmark.py

```
python3 run_benchmark.py [--frameworks xgboost lgbm rf linear]
                         [--tasks regression binary multiclass mnist adult]
                         [--sizes small medium large]
                         [--batch-sizes 1 10 100 1000 10000]
                         [--reps 200]
                         [--warmup 20]
                         [--time-budget 1.0]
                         [--threads 1]
                         [--min-parallel-rows 64]
                         [--csv PATH]
```

### gen_readme_tables.py

```
python3 gen_readme_tables.py RESULTS.csv [--readme README.md]
                             [--runtime-readme ../README.md] [--no-runtime-readme]
```

Rewrites the result tables in this README (the speedup matrices, the adult
pipeline's engine-only table and the footprint table) and the Performance table
of the top-level README from a `run_benchmark.py` CSV. A cell where ORT is
faster is marked † and listed under its table. The prose around the tables
quotes figures by hand; the script prints every ORT win in the run, all sizes
included, to check it against.
