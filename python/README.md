# OMLE Runtime

[![PyPI](https://img.shields.io/pypi/v/omle-runtime.svg)](https://pypi.org/project/omle-runtime/)
[![Tests](https://github.com/openmle/omle-runtime/actions/workflows/test.yml/badge.svg)](https://github.com/openmle/omle-runtime/actions/workflows/test.yml)

Fast inference for classical ML models, with a scikit-learn-style API.

`omle-runtime` loads `.omle` models and scores them through a native C++ runtime
with pybind11 bindings. Wheels are self-contained — protobuf and Abseil are
linked in statically, so there is nothing to install alongside.

```python
import numpy as np
import omle_runtime as omr

model = omr.load("model.omle", n_threads=4)   # thread-safe
X = np.random.randn(1000, 10).astype(np.float32)

scores = model.predict(X)         # (n_samples,)
proba  = model.predict_proba(X)   # (n_samples, n_outputs)
```

**Inputs and precision.** The model decides the precision it computes in: each
input is converted to the dtype its `InputSpec` declares, so a float32 array fed
to a float64 model is computed in float64, and the dtype of the caller's array
never changes the result. Feed float64 data to a float64 model to keep every
digit. Text goes in as `str` arrays: one string per row for a text column, and
for a per-row list of tokens or basket items (an input declared `[-1, -1]`, as
association-rules models read) a 2-D `dtype=object` array padded with `""`:

```python
baskets = np.array([["milk", "bread"], ["tea", ""]], dtype=object)
model.predict(baskets)   # the recommended items per row, padded with ""
```

Outputs come back in their own dtype: float64 values unrounded, labels and
recommended items as `str` arrays.

`Model` implements the scikit-learn estimator interface (`predict`,
`predict_proba`, `fit`, `get_params`, `set_params`, `n_features_in_`,
`feature_names_in_`), so it can be the final step of a `Pipeline`:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
pipe.predict(X)
```

Models can be saved with `pickle` or `joblib`. The saved object includes the
`.omle` model bytes, so loading it does not require the original file. Loading
recreates the native model with the original thread settings.

```python
import joblib

joblib.dump(model, "model.joblib")
model = joblib.load("model.joblib")
```

**Row errors.** A model can refuse a row's input, as scikit-learn's encoders
(`handle_unknown="error"`) and Spark's `StringIndexer` (`handleInvalid="error"`)
raise on a category they never saw. `predict` then raises `omr.RowError` (a
`RuntimeError`), naming the first row in error; `predict_rows` scores the other
rows, gives null (NaN, or `None`) for the outputs in error, and lists each:

```python
out, errors = model.predict_rows(df)        # df: one column per input
for e in errors:
    print(e.row, e.output, e.node, e.reason)
```

For repeated scoring on a thread, create a session once and reuse it:

```python
session = model.create_session()   # one per thread
scores = session.predict(X)
```

## Related packages

- [`omle`](https://pypi.org/project/omle/) — the model IR and converters
- [`omle-spark`](https://pypi.org/project/omle-spark/) — PySpark transformer

## License

Apache-2.0
