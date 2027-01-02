# OMLE Runtime

[![PyPI](https://img.shields.io/pypi/v/omle-runtime.svg)](https://pypi.org/project/omle-runtime/)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.openmle/omle-runtime.svg?label=maven%20%28java%29)](https://central.sonatype.com/artifact/io.github.openmle/omle-runtime)
[![Tests](https://github.com/openmle/omle-runtime/actions/workflows/test.yml/badge.svg)](https://github.com/openmle/omle-runtime/actions/workflows/test.yml)

High-performance C++ inference engine for classical machine learning models serialized in OMLE format. Supports batch prediction with multi-threaded execution, bindings for Python/NumPy and Java, and a stable C ABI for FFI integration. The Scala/Spark and PySpark bindings build on it from [omle-spark](https://github.com/openmle/omle-spark).

The runtime implements the OMLE standard in full: every model type, and every operator in the `omle.core`, `omle.feature`, `omle.ml` and `omle.text` domains.

## Installation

### Python

```bash
pip install omle-runtime
```

Wheels are self-contained: protobuf and Abseil are linked in statically, so
there is nothing to install alongside. Published for CPython 3.10-3.15 on
linux-x86_64, linux-aarch64, macos-arm64 and windows-x86_64. An Intel Mac
builds from source, which needs the native toolchain below.

### Java

```xml
<dependency>
  <groupId>io.github.openmle</groupId>
  <artifactId>omle-runtime</artifactId>
  <version>0.7.0</version>
</dependency>
```

The Maven Central badge above shows the latest release.

The published jar carries the native library for every supported platform at
JNA's own resource paths, so JNA extracts the right one at load time — no
native toolchain, and no `-Djna.library.path`. A jar built locally with
`mvn package` has no bundled library and does need pointing at one.

### Spark and PySpark

Provided by [omle-spark](https://github.com/openmle/omle-spark), a separate
project that depends on this one. See its README for installation (sbt,
Maven and pip), the Scala and PySpark APIs, and how the jars reach a Spark
class-path.

---

## Building

**Requirements:** CMake ≥ 3.16, C++17 compiler, Protobuf (3.x).

Release builds target AVX2 + FMA on x86, so binaries require a Haswell-era
or newer CPU (2013+); arm64 uses NEON, which every ARMv8 chip has. The
baseline is explicit rather than `-march=native` so a binary built on one
machine runs on another — the Python wheel is built from this same
configuration.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

**CMake options:**

| Option | Default | Description |
|---|---|---|
| `BUILD_TESTS` | `ON` | Build the gtest test suite |
| `BUILD_PYTHON` | `OFF` | Build the Python/pybind11 extension |

The build produces a shared library and two CLI tools, `omle-predict` and
`omle-benchmark`. Artifact names follow each platform's convention:

| Linux | macOS | Windows |
|---|---|---|
| `libomleruntime.so` | `libomleruntime.dylib` | `omleruntime.dll` |

There is one library, and it exports both surfaces: the C++ API
(`omle::rt::Model`, `omle::rt::Tensor`) and the flat C ABI from `omle/c_api.h`.
C++ callers such as omle-server link it directly; the Java bindings load the
same file through JNA and use only the C entry points, and omle-spark reaches it
through those.

Because the C++ surface crosses the shared-library boundary, a C++ consumer
should be built with the same compiler and standard library as the runtime.
Consumers that stick to the C ABI have no such constraint.

### Python extension

```bash
cmake -S . -B build -DBUILD_PYTHON=ON
cmake --build build
pip install -e python/
```

### JVM bindings (Java)

The Java bindings call the C ABI through JNA, so they need
the shared library `libomleruntime`, which the default build already produces —
no extra option and no Python toolchain required:

```bash
# 1. native shared library (libomleruntime)
cmake -S . -B build
cmake --build build

# 2. Java bindings  →  java/target/omle-runtime-<version>.jar
cd java && mvn package && cd ..
```

Point JNA at the directory holding `libomleruntime` with either `-Djna.library.path=<dir>`
or the binding-specific `-Dio.github.openmle.libpath=<dir>`.

This applies to a build from source, where the library sits in the build tree.
A **released** jar needs none of it: it carries `libomleruntime` for every
supported platform at the layout JNA searches, so `Native.load` finds and
extracts the right one on its own.

| | linux | macOS | Windows |
|---|---|---|---|
| x86-64 | yes | — | yes |
| arm64 | yes | yes | — |

Anything outside that table still needs a locally built library and one of the
two properties above.

## Performance

Speedup over the framework's own predictor, so `>1` means faster than native.
`small` models, `min` latency, Apple M3 Pro, **every engine pinned to one
thread** (numpy's BLAS included). Cells read *ORT / OMLE*; bold marks the faster
of the two. The adult pipeline is timed from the same DataFrame for every
engine. Full method, model configs, the medium and large sizes, correctness and
memory are in [`benchmark/README.md`](benchmark/README.md).

| Model | batch 1 | batch 10 | batch 100 | batch 1 000 | batch 10 000 |
|-------|----------:|----------:|----------:|----------:|----------:|
| xgb/regression | 12.16x / **24.67x** | 5.01x / **10.02x** | 1.01x / **2.61x** | 0.33x / **1.48x** | 0.28x / **1.36x** |
| xgb/binary | 9.45x / **20.59x** | 3.94x / **10.20x** | 0.89x / **2.92x** | 0.53x / **1.65x** | 0.49x / **1.40x** |
| xgb/multiclass | 6.59x / **16.41x** | 1.28x / **4.38x** | 0.31x / **1.75x** | 0.24x / **1.19x** | 0.23x / **1.09x** |
| xgb/mnist | 7.09x / **15.97x** | 1.86x / **4.48x** | 0.40x / **2.06x** | 0.29x / **1.78x** | 0.27x / **1.53x** |
| lgbm/regression | 3.94x / **7.28x** | 2.92x / **4.70x** | 2.21x / **3.57x** | 0.87x / **3.60x** | 0.74x / **3.52x** |
| lgbm/binary | 3.03x / **6.48x** | 1.21x / **4.36x** | 1.36x / **3.52x** | 1.57x / **3.58x** | 1.55x / **3.40x** |
| lgbm/multiclass | 1.97x / **3.95x** | 1.27x / **3.32x** | 0.77x / **3.64x** | 0.69x / **3.70x** | 0.69x / **3.72x** |
| lgbm/mnist | 2.25x / **4.06x** | 1.38x / **2.89x** | 0.79x / **3.00x** | 0.70x / **3.07x** | 0.67x / **2.21x** |
| sklearn-rf/regression | 655.28x / **1050.40x** | 176.76x / **179.61x** | 13.48x / **34.65x** | 2.02x / **9.41x** | 1.01x / **5.12x** |
| sklearn-rf/binary | 603.44x / **930.56x** | 203.88x / **258.24x** | 25.54x / **36.57x** | 4.01x / **4.24x** | 1.22x / **1.34x** |
| sklearn-rf/multiclass | 419.16x / **596.10x** | 90.09x / **128.89x** | 8.34x / **23.60x** | 1.36x / **4.56x** | 0.39x / **1.31x** |
| sklearn-linear/regression | 40.01x / **66.99x** | 37.96x / **59.89x** | 28.70x / **43.97x** | 8.85x / **17.49x** | 2.25x / **6.68x** |
| sklearn-linear/binary | 38.11x / **62.71x** | 33.71x / **57.23x** | 16.59x / **35.67x** | 3.18x / **9.98x** | 0.93x / **2.90x** |
| sklearn-linear/multiclass | 35.06x / **59.12x** | 28.05x / **44.90x** | 9.53x / **14.89x** | 1.94x / **3.36x** | 1.00x / **1.99x** |
| adult pipeline | 19.55x / **138.34x** | 18.68x / **101.25x** | 13.15x / **32.86x** | 3.16x / **6.11x** | 1.43x / **2.20x** |

**OMLE is ahead of ONNX Runtime in every cell above**, and in all but one of the
195 cells of the full run (every model at three sizes, five batch sizes each):
the large binary random forest at batch 1, by 0.3 µs of 7.

**Small batches are where the margin over native is largest.** At batch 1 OMLE
is 16–25x faster than XGBoost and 4.0–7.3x faster than LightGBM, because neither
framework's entry point is built for one row — XGBoost constructs a `DMatrix`
per call. scikit-learn's per-call validation and dispatch cost more still, so
OMLE is 59–67x faster on its linear models, about 600–1 050x on its random forests,
and 138x on the adult pipeline, whose native path re-runs the whole
`ColumnTransformer` every call while OMLE compiles it into the graph.

**The margin narrows with batch size but does not invert.** At batch 10 000 OMLE
holds 1.09–1.53x over XGBoost, 2.2–3.7x over LightGBM, 5.1x on the random forest
regressor, 6.7x on linear regression, 1.3–2.9x on the classifiers, and 2.2x on the
adult pipeline. ORT is the contrast: at batch 10 000 it falls below native on most
models, to 0.23x on `xgb/multiclass`, so it is a latency engine here.

**Linux x86-64.** The table is from Apple silicon. On an Intel Core Ultra 9 185H
with AVX2, OMLE is ahead of native in 194 of 195 cells and of ORT in 193. At batch
10 000 it holds 1.13–1.83x over XGBoost and 1.16–8.38x over LightGBM. The tables
are in [`benchmark/README.md`](benchmark/README.md#linux-x86-64).

**Threads.** Both XGBoost and LightGBM predict on *every core* unless told
otherwise — leave OMLE at its one-thread default against a stock XGBoost and you
are measuring core count, not kernels. At matched threads the lead holds: on
`lgbm/regression medium` at batch 10 000 OMLE is 7.05x faster with one thread
each and 7.94x with all 11 cores each, scaling 7.43x across them against
LightGBM's 6.59x.

**Tuning for throughput.** Two load-time settings, and the product is what
counts. They are `LoadOptions` fields in C++ (*C++ API* below), the same two
fields in the C API, and keyword arguments in Python; the JVM bindings take the
thread count only and leave the row floor at 64:

```cpp
omle::LoadOptions opts;
opts.n_threads         = 8;   // 0 = auto (hardware_concurrency); default 1
opts.min_parallel_rows = 64;  // per-thread row floor; default 64
```

A batch is split only once it holds `n_threads * min_parallel_rows` rows, so at
`n_threads = 8` anything under 512 rows still runs serially — raising the thread
count alone can leave mid-sized batches untouched. Serving batches in the
hundreds, lower `min_parallel_rows` alongside it; the benchmark README measures
2.7–5.1x left unclaimed at batches of 100–500 on the default.

`Session::run` is always serial on the calling thread whatever these are set to,
which is what you want when the server is already concurrent. `Model::predict` is
the one that uses the pool.

## C++ API

### Loading a model

```cpp
#include "omle/runtime.h"

// From file
auto result = omle::Model::load("model.omle");
if (!result.ok()) {
    std::cerr << result.message() << "\n";
    return 1;
}
auto model = std::move(*result);

// From memory buffer
auto result = omle::Model::load(data_ptr, data_size);
```

`Model::load` accepts an optional `LoadOptions`:

```cpp
omle::LoadOptions opts;
opts.n_threads         = 4;    // 0 = auto (hardware_concurrency), 1 = single-threaded
opts.min_parallel_rows = 64;   // rows per thread needed before the pool is used;
                               // a batch engages it at n_threads * this (see Performance)
opts.run_verification  = true; // run built-in correctness cases embedded in the model
opts.run_warmup        = true; // execute warmup passes to pre-populate caches

auto model = omle::Model::load("model.omle", opts).value();
```

### Batch prediction

```cpp
// Build input tensors (row-major float32)
omle::Tensor input = omle::Tensor::from_floats(n_samples, n_features, feature_data);

// Named inputs → named outputs
auto outputs = model->predict({{"features", input}}).value();
const omle::Tensor& scores = outputs.at("score");

// Access results row by row
for (int i = 0; i < scores.n_rows; ++i) {
    const float* row = scores.row(i);  // pointer to n_cols floats
}
```

### Session API (per-thread, reusable)

`Session` is cheaper than calling `predict()` in a tight loop because it retains its execution buffers between runs.

```cpp
auto session = model->create_session();

session->bind_input("features", omle::Tensor::from_floats(n, d, data));
omle::Status st = session->run();
if (!st.ok()) { /* handle error */ }

const auto& results = session->results();         // all outputs
auto score = session->get_output("score").value(); // single named output
```

### Tensor construction

```cpp
// Dense float32 — row-major layout
omle::Tensor t = omle::Tensor::from_floats(n_rows, n_cols, flat_vector);
omle::Tensor t = omle::Tensor::f32(n_rows, n_cols, fill_value);

// Sparse CSR float32
omle::Tensor t = omle::Tensor::sparse_csr_f32(
    n_rows, n_cols, values, col_indices, row_indptr, default_fill);

// Zero-copy view of an existing buffer
omle::Tensor t = omle::Tensor::from_buffer(
    omle::DataType::Float32, n_rows, n_cols, ptr, byte_count);
```

### Error handling

```cpp
// StatusOr<T> — carries either T or an ErrorCode + message
auto model_or = omle::Model::load("model.omle");
if (!model_or.ok()) {
    omle::ErrorCode code = model_or.code();   // e.g. ErrorCode::FileNotFound
    std::string msg         = model_or.message();
}
auto model = std::move(model_or).value();        // throws std::runtime_error if !ok()

// Status — success or error, no value
omle::Status st = session->run();
if (!st.ok()) { /* st.code(), st.message() */ }
```

### Model introspection

```cpp
for (const auto& inp : model->inputs())
    printf("input: %s\n", inp.name.c_str());

// A matrix input's column names, from its features (a name range expanded):
// one per column, "" for a column they do not name; empty for an [N] input.
for (const auto& col : model->inputs()[0].feature_names)
    printf("column: %s\n", col.c_str());

for (const auto& out : model->outputs())
    printf("output: %s  role: %d\n", out.name.c_str(), (int)out.role);
```

## C API

A stable C ABI is provided for use from any language with a C FFI.

```c
#include "omle/c_api.h"

// Load
omle_model_t* model = NULL;
omle_load_options_t opts = {0};
opts.n_threads = 1;
omle_status_t st = omle_model_load_file("model.omle", &opts, &model);
if (st != OMLE_OK) {
    fprintf(stderr, "%s\n", omle_last_error());
    return 1;
}

// Build input tensor
omle_tensor_t* input = NULL;
omle_tensor_create_f32(n_samples, n_features, data, &input);

// Predict
const char* input_name = "features";
omle_tensor_t* input_tensors[] = {input};
const char** out_names = NULL;
omle_tensor_t** out_tensors = NULL;
size_t n_outputs = 0;
st = omle_model_predict(model, 1, &input_name, input_tensors,
                           0, NULL, &n_outputs, &out_names, &out_tensors);

// Cleanup
omle_model_destroy(model);
omle_free_tensor(input);
```

Inputs of other types: `omle_tensor_create_f64` (float64, kept unrounded) and
`omle_tensor_create_strings(n_rows, n_cols, strings)` (a string column, or a
per-row list of tokens or items padded with `""`). Each output tensor has its
own dtype (`omle_tensor_dtype`); read a STRING output cell by cell with
`omle_tensor_string_at(tensor, row, col)`, since `omle_tensor_data` has no flat
layout for strings.

For repeated calls on one thread, a session skips the per-call tensor setup:
`omle_session_predict_into(session, input_name, n_rows, n_cols, input,
in_dtype, output_name, output, out_dtype)` binds a FLOAT32 or FLOAT64 input
without copying it, runs, and writes the named output into the caller's buffer
at the requested dtype (FLOAT32, FLOAT64, INT64 or INT32), converting by value.
`omle_session_predict_f32` is the same at float32 on both sides. For one input
per column, `omle_session_register_columns` fixes the column names and types
once, and `omle_session_run_registered` runs on that schema and leaves every
output in the session at its own dtype, read with `omle_session_get_output`.

`omle_model_input_num_feature_names(model, i)` and
`omle_model_input_feature_name(model, i, column)` give a matrix input's column
names, from its features (`InputSpec.featureNames()` in Java,
`InputSpec.feature_names` in Python): one per column, `""` for a column they do
not name, and none for an `[N]` input. omle-spark binds such an input to the
DataFrame columns they name.

`omle_format_version()` returns the OMLE format version this build reads
(`omle_runtime.FORMAT_VERSION` in Python, `Model.formatVersion()` in Java,
where `model.warnings()` returns the loader's advisories). It isn't written in the runtime's
sources: CMake reads it from the `// Format version:` line in the header of
`omle.proto` when the runtime is built, so bumping the proto is the whole bump. A runtime
reads models of its own minor version and older ones back to 0.6, the oldest
whose field numbers the format keeps, without a warning: a runtime reading 0.7
loads a 0.6.3 model. A newer minor (0.8) loads with a warning unless its
verification cases pass. A minor older than 0.6, or another major, is refused
whatever verification cases it carries, since it may number its fields
differently.

Error codes: `OMLE_OK`, `OMLE_ERR_FILE_NOT_FOUND`, `OMLE_ERR_PARSE`, `OMLE_ERR_INVALID_GRAPH`, `OMLE_ERR_VERIFICATION_FAILED`, `OMLE_ERR_MISSING_INPUT`, `OMLE_ERR_OUTPUT_NOT_PRODUCED`, `OMLE_ERR_OUTPUT_NOT_FOUND`, `OMLE_ERR_UNKNOWN_OPERATOR`, `OMLE_ERR_INVALID_ARGUMENT`.

## Python API

```python
import omle_runtime as rt
import numpy as np

model = rt.load("model.omle", n_threads=4)

X = np.random.rand(1000, 20).astype(np.float32)
labels = model.predict(X)        # the prediction output, in its own dtype
probs  = model.predict_proba(X)  # the probability output, always 2-D

# Session interface
session = model.create_session()
session.bind_input("features", X)
session.run()
result = session.get_output("score")
```

Each input is converted to the dtype its `InputSpec` declares (the model
computes the same whatever array it is given), and outputs come back in their
own dtype: a classifier's labels as int64, float64 probabilities as float64.
A `Session` returns exactly what its `Model` returns; it reuses its buffers
between calls and passes a C-contiguous float32 or float64 array straight to
the runtime, skipping the general input handling (under 1 µs a call, which
is a large share of a one-row prediction). Each call
returns a new array. String inputs take `str` arrays; a per-row list of tokens or basket
items (an input declared `[-1, -1]`) a 2-D `dtype=object` array padded with
`""`. The GIL is released during inference.

`InputSpec.feature_names` is a matrix input's column names, from its features
(one per column, `""` for a column they do not name; empty for an `[N]` input).
A pandas DataFrame holding every column a single matrix input's features name
is read in their order, not by position, as a DataFrame holding every input of
a model with several is.

## Java API

Maven coordinates `io.github.openmle:omle-runtime`, built with `mvn package` in `java/`.
The version comes from the git tag — `mvn -Drevision=<version>` in CI, and an
untagged local build produces `0.1.0-SNAPSHOT`.
The `io.github.openmle` namespace is the GitHub-backed one on Maven Central: it is
verified by owning the [openmle](https://github.com/openmle) GitHub organization, so
publishing needs no custom domain.
The binding is a JNA wrapper over the C ABI, so the native `libomleruntime` has to
be loadable at run time. The released jar bundles it for the platforms listed
above and JNA extracts it automatically, so a consumer of that jar configures
nothing. Building from source, point JNA at the build output with
`jna.library.path` or `-Dio.github.openmle.libpath=<dir>`.

`Model`, `Session` and `Tensor` all implement `AutoCloseable`; use
try-with-resources so the native handles are released deterministically.

```java
import io.github.openmle.runtime.Model;
import io.github.openmle.runtime.Session;

// Load from a file (or Model.loadBytes(byte[]) for an in-memory model).
// The second argument is the thread count; the single-argument form uses 1.
try (Model model = Model.loadFile("model.omle", 4)) {

    System.out.println(model.numInputs() + " inputs, " + model.numOutputs() + " outputs");

    // Stateless batch prediction: one row per sample.
    float[][] X = {
        {0.1f, 0.9f},
        {0.7f, 0.2f},
    };
    float[] scores = model.predict(X);       // flat, n_samples * n_outputs

    // Or pass an already-flat array to avoid the row-array allocation.
    float[] flat = {0.1f, 0.9f, 0.7f, 0.2f};
    float[] same = model.predict(flat, 2, 2);

    // Reusable per-thread session — create one per thread, not one per call.
    try (Session session = model.createSession()) {
        float[] s = session.predict(X);
    }
}
```

`Model.loadFile` and `Model.loadBytes` throw `OMLEException` on a missing file,
an unparseable model, or an invalid graph.

For schema-driven input, `predictColumns(String[] names, int[] types, Object[] cols, int nRows)`
feeds named columns directly, which suits models converted from a pipeline whose
inputs are scalar columns rather than one assembled vector.

`predictNamed(String[] names, Tensor[] tensors)` takes one tensor per input, of
any type: `Tensor.ofFlat(double[], rows, cols)` keeps float64 values unrounded,
and `Tensor.ofStringRows(String[][])` passes a per-row list of strings (tokens,
basket items) padded with `""`, which the column API cannot carry.

Outputs come back in their own dtype: `Output.getDouble` / `doubleData` at full
width, `getString` / `stringData` / `rowStrings` for string outputs (a label, or
the items an association-rules model recommends). `get` / `data` still return
float32 and throw on a string output.

## CLI tools

Both tools are statically linked, so they run from anywhere with nothing beside
them. A source build leaves both in the build directory, where they are invoked
as `./omle-predict`.

Only `omle-predict` ships in the wheel, where `pip install omle-runtime` puts it
on `PATH`. `omle-benchmark` is a tool for tuning the runtime rather than using
it, so it is not worth ~1.5 MB in every wheel — build from source to get it.

### `omle-predict`

```
omle-predict <model.omle> [features.csv] [predictions.csv]
```

Input CSV: one sample per line, comma-separated floats, no header. Without it,
the metadata is printed and nothing is scored; without `predictions.csv`, the
input is scored but not written. Predictions go to the file, never to stdout.

```console
$ omle-predict model.omle features.csv predictions.csv
Model loaded: 2 features, 1 outputs

Inputs (1):
  X                     dtype=11        shape=[-1,2]

Outputs (1):
  score                 dtype=0         role=0     shape=[]

Scored 4 records (2 features in, 1 column out) in 0.02 ms
Wrote 4 rows to predictions.csv
```

### `omle-benchmark`

```
omle-benchmark <model.omle> [n_samples] [n_threads] [n_warmup] [n_reps]
```

Generates random inputs and reports mean, min and max latency in milliseconds,
throughput in samples/sec, and resident memory. Only the model is required; the
remaining arguments are positional.

```bash
omle-benchmark model.omle 10000 4 5 20
```

## Running tests

```bash
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build
cd build && ctest --output-on-failure
```

The binding suites are separate, and both need `libomleruntime` built first (see
[JVM bindings](#jvm-bindings-java)):

```bash
cd java  && mvn test     # JUnit 5: loading, schema, tensors, sessions
```

## Architecture notes

**Graph execution** — models are compiled into a static DAG of `GraphNode` objects sharing a `ValueStore` (name → tensor map). Each node reads its declared inputs and writes its outputs; no dynamic dispatch after load. Model types compose freely: any combination can be nested into a single graph via the `Composite` node type, which runs its sub-DAG in an isolated scope.

**Thread model** — a fixed-size `ThreadPool` is created once at load time. `Model::predict` uses `parallel_for` to divide the batch across threads. `Session::run` always executes serially on the calling thread, making it suitable for per-request use in an already-concurrent server.

**Memory** — model nodes read their inputs in place rather than copying them, and large tensor buffers (256 KB and up) are kept per thread when freed and reused by the next call: the system allocator returns large blocks to the OS, so a fresh multi-MB intermediate page-faulted on every call. Each thread keeps at most 16 such buffers and 32 MB, freed when the thread exits.

**Precision** — precision is part of the model. An input declares the data the model takes, and supplied data is converted to that dtype on the way in; constants are read at their declared width (a FLOAT64 constant is never narrowed), and each node computes at the width its type rule gives: float32 when every numeric input is float32, else float64 (a number computed from string inputs alone, such as a lookup by category, is float64). A step the source framework runs in float32 (Spark ALS's dot product, scikit-learn's tree comparisons) is expressed in the model, with Cast nodes or float32 thresholds. Two conforming runtimes can still differ in the last bits, from operation order and the rounding of library functions.

**Text** — case mapping (the Lowercase operator, the tokenizers' `lowercase` attribute, SQL `LOWER`/`UPPER`) is full Unicode, from tables generated from Python's Unicode data by `scripts/gen_unicode_tables.py`; Σ lowers to ς where it ends a word, as Python and Java lower it (Unicode's Final_Sigma condition). `(?u)` word-run token patterns, scikit-learn's default among them, match Unicode word characters as Python's `re` does; other patterns run on `std::regex` with ASCII classes. Character classification never consults the C locale.

**Expressions** — `Derive` and the other expression-bearing nodes evaluate every function of the `omle.functions` registry with the spec's null rules: null is NaN, strict functions propagate it, `and` / `or` are three-valued, `if` with a null condition gives null, and a string result has no null (the empty string stands for it). `mod` keeps the dividend's sign, division by zero is null, `substring` is 0-based in code points, and the normal-distribution functions use Wichura's AS 241 for the inverse. omle.js evaluates the same functions to the same results.

**Operators** — every operator of the registries is implemented as specified; an attribute value outside the specification (an unknown `KernelPCA` kernel, say) is an error at run time rather than a fallback. The `LOGIT`, `PROBIT`, `CLOGLOG`, `CAUCHIT` and `LOGLOG` post-transforms apply the inverse of the link they name (`PROBIT` is the standard normal CDF, computed with `erfc` so its tail keeps its relative precision), and `PolynomialFeatures` without `powers` generates scikit-learn's terms in scikit-learn's order.

**Sparse tensors** — CSR (Compressed Sparse Row) format is supported throughout. Most compute nodes convert to dense float32 on first use; the schema preprocessing node handles missing-value policies before any model node runs.

**Anomaly-detection outputs** — these models expose a `score` / `decision_value` / `prediction` contract: `score` is the detector's normalized score where higher means more normal, `decision_value` is `score - offset`, and `prediction` is `+1` for an inlier and `-1` for an outlier. A node gets whichever of the three it declares, so a score-only model stays a single output.

**Verification** — model files may embed reference input/output pairs. With
`LoadOptions::run_verification = true` (the default), the runtime checks numeric
outputs at load time. Finite values must agree within the declared tolerance.
NaN matches only NaN, and infinities must have the same sign. A mismatch
reports the output name and element index.

The loader checks composite scopes even when verification is disabled. Each
composite can read its declared inputs under their local names and the outputs
of earlier nodes in that scope. Only declared outputs leave the composite.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and the checks a
change needs to pass, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community
expectations.

## License

[Apache License 2.0](LICENSE)
