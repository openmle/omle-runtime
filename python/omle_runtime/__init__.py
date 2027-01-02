"""
omle_runtime — fast inference for classical ML models.

pybind11 bindings over the omle C API.  Requires the compiled
omle_ext extension module (built with cmake -DBUILD_PYTHON=ON).

The :class:`Model` class follows the scikit-learn estimator interface:
``predict``, ``predict_proba``, ``fit`` (no-op), ``get_params``,
``set_params``, ``n_features_in_``, and ``feature_names_in_`` are all
present, so ``Model`` can be used as the final step of a
``sklearn.pipeline.Pipeline``.

Quick start::

    import omle_runtime as omr
    import numpy as np

    model   = omr.load("model.omle", n_threads=4)   # thread-safe
    session = model.create_session()               # one per thread

    X = np.random.randn(1000, 10).astype(np.float32)

    # sklearn-style (Model or Session):
    scores = model.predict(X)          # (n_samples,)  — single-output
    proba  = model.predict_proba(X)    # (n_samples, n_outputs)

    # or via Session (avoids per-call session creation):
    scores = session.predict(X)

    # Pipeline example:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe.predict(X)
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Union

import numpy as np


# ---------------------------------------------------------------------------
# Windows DLL search path
# ---------------------------------------------------------------------------
# omle_ext.pyd links omleruntime.dll, which in turn links libprotobuf and
# Abseil. Since Python 3.8 an extension module's dependent DLLs are resolved
# against the system directories, the directory holding the .pyd, and whatever
# os.add_dll_directory() has registered — PATH is deliberately not consulted.
# omleruntime.dll sits next to the .pyd so it resolves on its own, but protobuf
# and Abseil usually live in a conda or vcpkg prefix, and without this the
# import fails with a bare "DLL load failed".
#
# Only OMLE_RUNTIME_DLL_PATH is registered, not PATH. Registered directories
# are searched before System32 and in no specified order, so registering all
# of PATH let another tool's copy of a DLL shadow the intended one and the
# import failed with "The specified procedure could not be found".
#
# The cookies returned by add_dll_directory() unregister the directory when
# closed, so they are parked in a module-level list to keep them alive.
_dll_directories = []

if sys.platform == "win32":
    _candidates = [os.path.dirname(os.path.abspath(__file__))]
    _candidates += os.environ.get("OMLE_RUNTIME_DLL_PATH", "").split(os.pathsep)

    _seen = set()
    for _d in _candidates:
        if not _d:
            continue
        try:
            _key = os.path.normcase(os.path.abspath(_d))
            if _key in _seen or not os.path.isdir(_key):
                continue
            _seen.add(_key)
            _dll_directories.append(os.add_dll_directory(_key))
        except OSError:
            # An unreadable or malformed PATH entry is not worth failing over.
            continue

# pybind11 extension — required
try:
    from omle_runtime import omle_ext as _ext
except ImportError as _e:
    raise ImportError(
        "omle_runtime: could not import the pybind11 extension 'omle_ext'.\n"
        f"Underlying error: {_e}\n"
        "If the module is missing, build it with:\n"
        "    cmake -DBUILD_PYTHON=ON .. && cmake --build . --target omle_ext\n"
        "If it was found but failed to load, a dependent shared library "
        "(omle_runtime, protobuf, Abseil) is not on the loader's search path; "
        "on Windows point OMLE_RUNTIME_DLL_PATH at the directory holding them."
    ) from _e

#: The OMLE format version this runtime reads ("MAJOR.MINOR.PATCH"), taken from
#: the header of omle.proto when the native library was built.
FORMAT_VERSION: str = _ext.format_version()


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DataType(IntEnum):
    Unknown   = 0
    Bool      = 1
    Int8      = 2
    Int16     = 3
    Int32     = 4
    Int64     = 5
    UInt8     = 6
    UInt16    = 7
    UInt32    = 8
    UInt64    = 9
    Float16   = 10
    Float32   = 11
    Float64   = 12
    String    = 13
    Bytes     = 14
    Date      = 15
    Time      = 16
    Timestamp = 17


class OutputRole(IntEnum):
    Unspecified      = 0
    Prediction       = 1
    Probability      = 2
    Score            = 3
    Confidence       = 4
    StandardError    = 5
    StandardDev      = 6
    Residual         = 7
    TransformedValue = 8
    EntityId         = 9
    Affinity         = 10
    Contribution     = 11
    Intermediate     = 12


# ---------------------------------------------------------------------------
# Spec dataclasses  (returned by Model.inputs / Model.outputs)
# ---------------------------------------------------------------------------

@dataclass
class InputSpec:
    name:  str
    dtype: DataType
    shape: List[int]
    # A matrix input's column names, from its features (format 0.7): one per
    # column, "" for a column they do not name. Empty for an [N] input and for
    # one whose features name none of its columns.
    feature_names: List[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"InputSpec(name='{self.name}', shape={self.shape})"


@dataclass
class OutputSpec:
    name:  str
    dtype: DataType
    shape: List[int]
    role:  OutputRole = OutputRole.Unspecified

    def __repr__(self) -> str:
        return f"OutputSpec(name='{self.name}', shape={self.shape})"


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _read_spec(model_ptr: int, idx: int, is_output: bool):
    fn = _ext.model_output_spec if is_output else _ext.model_input_spec
    result = fn(model_ptr, idx)
    if is_output:
        name, dtype_int, shape, role_int = result
        dtype = DataType(dtype_int)
        try:
            role = OutputRole(role_int)
        except ValueError:
            role = OutputRole.Unspecified
        return OutputSpec(name=name, dtype=dtype, shape=list(shape), role=role)
    name, dtype_int, shape = result
    dtype = DataType(dtype_int)
    return InputSpec(name=name, dtype=dtype, shape=list(shape),
                     feature_names=list(_ext.model_input_feature_names(model_ptr, idx)))


def _dict_to_array(d: dict, output_specs: List[OutputSpec]) -> np.ndarray:
    cols = [d[s.name] for s in output_specs if s.name in d]
    if not cols:
        cols = list(d.values())
    return np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]


def _temporal_frame(X, inputs):
    """X with its DATE and TIMESTAMP input columns as the numbers the format
    stores: days since 1970-01-01 and milliseconds since the epoch, rounded
    down; NaN for a missing value. A column of datetime64 values, of
    datetime.date / datetime.datetime objects or pandas Timestamps converts; a
    numeric one is taken to hold those numbers already. A naive datetime is
    UTC; an aware one is converted to it."""
    try:
        import pandas as pd
    except ImportError:
        return X
    kinds = {s.name: s.dtype for s in inputs
             if s.dtype in (DataType.Date, DataType.Timestamp)}
    if not kinds or not isinstance(X, pd.DataFrame):
        return X
    out = None
    for name, dtype in kinds.items():
        if name not in X.columns:
            continue
        col = X[name]
        if col.dtype.kind in "iufb":
            continue
        t = pd.to_datetime(col, utc=True).dt.tz_convert(None)
        ns = t.to_numpy(dtype="datetime64[ns]").view("i8")
        unit = 86_400_000_000_000 if dtype == DataType.Date else 1_000_000
        vals = np.floor_divide(ns, unit).astype(np.float64)
        vals[t.isna().to_numpy()] = np.nan
        if out is None:
            out = X.copy()
        out[name] = vals
    return X if out is None else out


def _align_frame(X, inputs):
    """Reorder a DataFrame's columns to match the model's named inputs.

    A numeric DataFrame becomes a matrix by position, which used to be fed to
    a model with several named inputs as-is: a frame whose columns came in a
    different order than the model's inputs silently predicted from the wrong
    columns. A frame holding every input name is reordered to the inputs'
    order; one missing an input raises. A frame holding every column a single
    matrix input's features name is reordered to them. Anything else passes
    through.
    """
    try:
        import pandas as pd
    except ImportError:
        return X
    if not isinstance(X, pd.DataFrame):
        return X
    X = _temporal_frame(X, inputs)
    if len(inputs) == 1:
        names = inputs[0].feature_names
        if names and all(names) and list(X.columns) != names and \
                all(n in X.columns for n in names):
            return X[names]
        return X
    if len(inputs) < 2:
        return X
    names = [s.name for s in inputs]
    if list(X.columns) == names:
        return X
    missing = [n for n in names if n not in X.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing model input column(s) {missing}; "
            f"the model's inputs are {names}")
    return X[names]


def _df_has_strings(df) -> bool:
    """Return True if any column of df has a string/object dtype."""
    try:
        import pandas as pd
        return any(
            df[c].dtype == object or pd.api.types.is_string_dtype(df[c])
            for c in df.columns
        )
    except Exception:
        return False


def _prepare_col_data(df, col_str_mask=None):
    """Return (col_names, col_data) for _ext.model_predict_columns / session_bind_columns.

    Each entry in col_data is either a float32 ndarray (for numeric columns)
    or a numpy object ndarray (for string/object columns).  The C++ extension
    handles encoding via PyUnicode_AsUTF8 — no Python .encode() overhead.

    col_str_mask: optional pre-computed list[bool] per column; skips dtype checks.
    """
    import pandas as pd
    col_names = [str(c) for c in df.columns]
    col_data: list = []
    for i, col in enumerate(df.columns):
        s = df[col]
        is_str = col_str_mask[i] if col_str_mask is not None else (
            s.dtype == object or pd.api.types.is_string_dtype(s))
        if is_str:
            # to_numpy(dtype=object), not .values: pandas 3.0 stores strings in
            # an Arrow-backed StringDtype whose .values is an ArrowStringArray,
            # not the numpy object array the C++ side reads PyObject* out of.
            arr = s.to_numpy(dtype=object)
            # A missing value (None, NaN or pandas.NA) goes to the runtime as a
            # null string, distinct from "": the extension reads it as one.
            # It matches a null category, which is how converters record a
            # category learned from missing values.
            col_data.append(arr)
        else:
            # Keep float64 columns at full width. Narrowing here and scaling
            # afterwards is not the same as scaling in float64 and narrowing
            # once, and the ulp of difference is enough to move a value across
            # a tree split threshold. Anything else still goes over as float32.
            vals = s.to_numpy()
            # Integers go over as float64 too. float32 carries only 24 bits of
            # mantissa, so an int64 column silently loses values above 2**24 --
            # 16777217 arrives as 16777216. float64 is exact to 2**53, which
            # covers ids, counts and epoch-second timestamps. Beyond that a
            # true integer column type would be needed.
            dt = (np.float64
                  if vals.dtype == np.float64 or vals.dtype.kind in "iu"
                  else np.float32)
            col_data.append(np.ascontiguousarray(vals, dtype=dt))
    return col_names, col_data


def _session_run_array(session_ptr: int, arr: np.ndarray,
                       output_specs: List[OutputSpec], input_name: str,
                       inputs: "Optional[List[InputSpec]]" = None) -> np.ndarray:
    """Session run with a dense numpy input array.

    Binds float64 input as float64. Forcing float32 here would make a Session
    score differently from Model.predict on the same array, since that path
    now carries the caller's width through.

    A model with several named inputs gets one tensor per input, sliced from
    the array by each input's width, as Model.predict does. Binding the whole
    array under the first input's name left the others unbound, and every such
    model failed with "missing input".
    """
    if inputs and len(inputs) > 1:
        widths = [s.shape[1] if len(s.shape) >= 2 and s.shape[1] > 0 else 1 for s in inputs]
        bounds = np.cumsum([0] + widths)
        parts = [(s.name, np.ascontiguousarray(arr[:, bounds[i]:bounds[i + 1]]))
                 for i, s in enumerate(inputs)]
    else:
        parts = [(input_name, arr)]
    ptrs = []
    try:
        _ext.session_clear_inputs(session_ptr)
        for name, a in parts:
            if a.dtype == np.float64:
                t_ptr = _ext.tensor_create_f64(a.shape[0], a.shape[1], a)
            else:
                t_ptr = _ext.tensor_create_f32(a.shape[0], a.shape[1], a)
            ptrs.append(t_ptr)
            _ext.session_bind_input(session_ptr, name, t_ptr)
        _ext.session_run(session_ptr)
    finally:
        for t_ptr in ptrs:
            _ext.free_tensor(t_ptr)
    cols = [_ext.tensor_read(_ext.session_get_output(session_ptr, s.name))
            for s in output_specs]
    return np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------

def _coerce(
    X,
    expected_features: int = 0,
) -> np.ndarray:
    """Return X as a C-contiguous 2-D float array, validating feature count.

    Accepts numpy arrays, pandas DataFrames (numeric), scipy sparse matrices,
    Python list / nested list, or :class:`Tensor`.
    A 1-D input is treated as a single sample ``(1, n_features)``.

    float64 input stays float64; everything else becomes float32. The dense
    entry path used to narrow unconditionally, which meant an all-numeric
    DataFrame lost precision before the first operator ran -- the columns
    path (taken only when some column is a string) already kept full width,
    so the same model scored differently depending on whether it happened to
    have a string feature.
    """
    # Fast path: already the right format — avoid all numpy overhead
    if (isinstance(X, np.ndarray) and X.dtype in (np.float32, np.float64)
            and X.ndim == 2 and X.flags['C_CONTIGUOUS']):
        if expected_features > 0 and X.shape[1] != expected_features:
            raise ValueError(
                f"X has {X.shape[1]} feature(s) but model expects {expected_features}."
            )
        return X

    # scipy sparse → dense
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
    except ImportError:
        pass

    if isinstance(X, Tensor):
        arr = X.numpy()
    else:
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame):
                X = X.values
        except ImportError:
            pass
        arr = np.asarray(X)
        # Integers go over as float64 for the same reason _prepare_col_data
        # sends them that way: float32 carries 24 bits of mantissa, so an id
        # or count above 2**24 would arrive as a different number.
        want = (np.float64
                if arr.dtype == np.float64 or arr.dtype.kind in "iu"
                else np.float32)
        arr = np.asarray(arr, dtype=want)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"Input must be 1-D or 2-D, got {arr.ndim}-D")

    if expected_features > 0 and arr.shape[1] != expected_features:
        raise ValueError(
            f"X has {arr.shape[1]} feature(s) but model expects {expected_features}."
        )

    dt = np.float64 if arr.dtype == np.float64 else np.float32
    return np.ascontiguousarray(arr, dtype=dt)


def _maybe_squeeze(arr: np.ndarray, squeeze: bool, n_outputs: int) -> np.ndarray:
    if squeeze and n_outputs == 1 and arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    return arr


# ---------------------------------------------------------------------------
# Tensor  (pure Python — no C handle)
# ---------------------------------------------------------------------------

class Tensor:
    """Named, typed data container backed by a NumPy float32 array.

    Parameters
    ----------
    data : array-like
        Converted to ``float32`` C-contiguous automatically.
        A 1-D array is treated as a single sample ``(1, n_features)``.
    name : str, optional
        Logical name (e.g. the output column name).
    dtype : DataType, optional
        Declared element type (informational; storage is always float32).
    """

    def __init__(
        self,
        data: Union[np.ndarray, "pd.DataFrame", list],
        name: str = "",
        dtype: DataType = DataType.Float32,
    ) -> None:
        try:
            import pandas as pd
            if isinstance(data, pd.DataFrame):
                data = data.values
        except ImportError:
            pass
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 2:
            raise ValueError(f"Tensor data must be 1-D or 2-D, got {arr.ndim}-D")
        self._arr  = np.ascontiguousarray(arr)
        self.name  = name
        self.dtype = dtype

    @property
    def shape(self) -> tuple:
        return self._arr.shape

    @property
    def n_rows(self) -> int:
        return self._arr.shape[0]

    @property
    def n_cols(self) -> int:
        return self._arr.shape[1] if self._arr.ndim == 2 else 1

    def numpy(self) -> np.ndarray:
        """Return the underlying NumPy array (zero-copy)."""
        return self._arr

    def __repr__(self) -> str:
        tag = f"'{self.name}'" if self.name else "unnamed"
        return f"<omle_runtime.Tensor {tag} shape={self.shape}>"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _restore_model(data: bytes, n_threads: int, min_parallel_rows: int) -> "Model":
    return Model.load_bytes(data, n_threads=n_threads,
                            min_parallel_rows=min_parallel_rows)


from typing import NamedTuple  # noqa: E402

#: Raised when a row's input is one the model refuses (the omle spec's row
#: errors: an encoder's on_unknown / on_missing "error", or error_if). Its
#: message names the first row in error, the node and the reason. A subclass
#: of RuntimeError, as every error of a call is.
RowError = _ext.RowError


class RowErrorReport(NamedTuple):
    """A row error, as :meth:`Model.predict_rows` reports it."""
    row: int       # in the batch
    output: str    # the model output in error
    node: str      # the node that raised it
    reason: str


class Model:
    """Immutable model handle — thread-safe.

    Load via :func:`load` / :func:`load_bytes`, or the class methods below.
    Multiple threads may call :meth:`predict` or :meth:`create_session` concurrently.
    """

    def __init__(self, ptr: int, inputs: List[InputSpec], outputs: List[OutputSpec]) -> None:
        self._ptr     = ptr
        self._inputs  = inputs
        self._outputs = outputs
        self._model_bytes = None
        self._n_threads = 1
        self._min_parallel_rows = 64

    @classmethod
    def _from_ptr(cls, ptr: int) -> "Model":
        n_in  = _ext.model_num_inputs(ptr)
        n_out = _ext.model_num_outputs(ptr)
        # The C library may over-report num_inputs for matrix inputs (it counts
        # columns rather than named input tensors). Stop reading at the first error.
        ins: List[InputSpec] = []
        for i in range(n_in):
            try:
                ins.append(_read_spec(ptr, i, False))
            except RuntimeError:
                break
        outs: List[OutputSpec] = []
        for i in range(n_out):
            try:
                outs.append(_read_spec(ptr, i, True))
            except RuntimeError:
                break
        return cls(ptr, ins, outs)

    @classmethod
    def load(cls, path: str, *, n_threads: int = 1, min_parallel_rows: int = 64) -> "Model":
        """Load from a protobuf binary file.

        Reads the file in Python rather than handing the path to the
        extension, so the Model keeps the bytes it was built from and can be
        pickled.  A consequence worth knowing: an unreadable path raises the
        matching OSError subclass — FileNotFoundError, PermissionError,
        IsADirectoryError — while a readable file whose contents are not a
        valid model still raises RuntimeError from load_bytes.
        """
        with open(path, "rb") as file:
            return cls.load_bytes(file.read(), n_threads=n_threads,
                                  min_parallel_rows=min_parallel_rows)

    @classmethod
    def load_bytes(cls, data: bytes, *, n_threads: int = 1, min_parallel_rows: int = 64) -> "Model":
        """Load from a bytes object (e.g. from a database or object store)."""
        ptr = _ext.model_load_memory(data, n_threads, min_parallel_rows)
        model = cls._from_ptr(ptr)
        model._model_bytes = data
        model._n_threads = n_threads
        model._min_parallel_rows = min_parallel_rows

        # Advisories the loader collected rather than printed — a schema version
        # this build does not recognise on a model with no verification cases to
        # settle it, for instance. Raised through the warnings module so they can
        # be filtered, captured in tests, or escalated with -W error, none of
        # which is possible for a library that writes to stderr.
        for message in _ext.model_warnings(ptr):
            warnings.warn(f"omle-runtime: {message}", RuntimeWarning,
                          stacklevel=3)
        return model

    def __reduce__(self):
        """Rebuild the native handle from the embedded model on unpickle."""
        return (_restore_model, (self._model_bytes, self._n_threads,
                                 self._min_parallel_rows))

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _ext.free_model(self._ptr)
            self._ptr = None

    # ------------------------------------------------------------------
    # sklearn-compatible attributes
    # ------------------------------------------------------------------

    @property
    def n_features_in_(self) -> int:
        """Number of input features seen at fit time (sklearn convention)."""
        if len(self._inputs) == 1 and len(self._inputs[0].shape) == 2:
            return self._inputs[0].shape[1]
        return len(self._inputs)

    @property
    def feature_names_in_(self) -> np.ndarray:
        """Input feature names as a numpy string array (sklearn convention)."""
        return np.array([s.name for s in self._inputs])

    # ------------------------------------------------------------------
    # Omle-style schema accessors
    # ------------------------------------------------------------------

    @property
    def num_inputs(self) -> int:
        return len(self._inputs)

    @property
    def num_outputs(self) -> int:
        return len(self._outputs)

    @property
    def inputs(self) -> List[InputSpec]:
        return self._inputs

    @property
    def outputs(self) -> List[OutputSpec]:
        return self._outputs

    # ------------------------------------------------------------------
    # Session factory
    # ------------------------------------------------------------------

    def create_session(self) -> "Session":
        """Return a new per-thread :class:`Session` backed by this model."""
        return Session(_ext.session_create(self._ptr), self)

    # ------------------------------------------------------------------
    # sklearn estimator protocol
    # ------------------------------------------------------------------

    def fit(self, X, y=None) -> "Model":
        """No-op — model is pre-trained.  Validates input shape and returns self."""
        _coerce(X, self.n_features_in_)
        return self

    def get_params(self, deep: bool = True) -> dict:
        """Return estimator parameters (empty — loaded models have no hyperparameters)."""
        return {}

    def set_params(self, **params) -> "Model":
        """Set estimator parameters (no-op)."""
        return self

    def __sklearn_is_fitted__(self) -> bool:
        """Always fitted: the model was trained before it was exported."""
        return True

    def __sklearn_tags__(self):
        """Estimator tags for scikit-learn >= 1.6.

        Since 1.6, sklearn reads every estimator's tags through this method —
        ``Pipeline`` does so on construction of its fit path — and an object
        without it fails with "'Model' object has no attribute
        '__sklearn_tags__'". The usual way to get it is inheriting from
        ``BaseEstimator``; defining it here instead keeps scikit-learn an
        optional dependency. It is imported only when sklearn itself asks, so
        sklearn is necessarily installed by then. Older sklearn never calls it.
        """
        from sklearn.utils import ClassifierTags, InputTags, Tags, TargetTags

        # A probability output identifies a classifier. A prediction output
        # alone could be a regressor or a clusterer, so the type is left unset
        # rather than guessed.
        is_classifier = any(o.role == OutputRole.Probability for o in self._outputs)
        return Tags(
            estimator_type="classifier" if is_classifier else None,
            # fit() is a no-op that ignores y.
            target_tags=TargetTags(required=False),
            classifier_tags=ClassifierTags() if is_classifier else None,
            # Pre-trained: usable without calling fit().
            requires_fit=False,
            # predict() takes numpy arrays, scipy sparse matrices and pandas
            # DataFrames with string (categorical) columns, and passes NaN to
            # the model as a missing value rather than rejecting it.
            input_tags=InputTags(sparse=True, categorical=True, string=True,
                                 allow_nan=True),
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _is_per_feature(self) -> bool:
        """Return True when model uses multiple 1-D per-feature inputs."""
        return len(self._inputs) > 1

    def _predict_raw(self, arr: np.ndarray, output_specs: List[OutputSpec]) -> np.ndarray:
        """Dispatch to named or single-tensor prediction based on input layout."""
        filter_names = [s.name for s in output_specs]
        if self._is_per_feature():
            inputs = {spec.name: arr[:, i:i+1] for i, spec in enumerate(self._inputs)}
        else:
            in_name = self._inputs[0].name if self._inputs else "input"
            inputs = {in_name: arr}
        result = _ext.model_predict(self._ptr, inputs, filter_names)
        return _dict_to_array(result, output_specs)

    def predict_rows(self, X, outputs=None):
        """Score X, with row errors reported instead of raised.

        ``predict`` raises :class:`RowError` for a row whose input the model
        refuses; this gives every other row's results, an output in error
        null for its row (NaN, or None for a string), and the errors.

        Parameters
        ----------
        X : pandas.DataFrame
            One column per model input.
        outputs : list of str, optional
            The outputs to compute; all of them by default.

        Returns
        -------
        (dict, list)
            ``{output name: ndarray}``, and a :class:`RowErrorReport` per row
            and output in error, in row order.
        """
        import pandas as pd
        if not isinstance(X, pd.DataFrame):
            raise TypeError("predict_rows takes a pandas DataFrame, one column per input")
        col_names, col_data = _prepare_col_data(_temporal_frame(X, self._inputs))
        names = list(outputs) if outputs else [s.name for s in self._outputs]
        result, errors = _ext.model_predict_columns_rows(self._ptr, col_names, col_data, names)
        return ({k: np.asarray(v) for k, v in result.items()},
                [RowErrorReport(*e) for e in errors])

    def predict(
        self,
        X: Union[np.ndarray, "pd.DataFrame", "scipy.sparse.spmatrix", Tensor, list],
    ) -> np.ndarray:
        """Thread-safe batch inference (sklearn-compatible).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Accepts numpy arrays, pandas DataFrames (including mixed-type),
            scipy sparse matrices, Python lists, or :class:`Tensor`.

        Returns
        -------
        np.ndarray
            Shape ``(n_samples,)`` for single-output models,
            ``(n_samples, n_outputs)`` for multi-output models.
        """
        if self._is_string_matrix(X):
            pred_specs = self._pred_specs()
            result = _ext.model_predict(self._ptr, {self._inputs[0].name: X},
                                        [s.name for s in pred_specs])
            return _maybe_squeeze(_dict_to_array(result, pred_specs), True, 1)
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame) and _df_has_strings(X):
                pred_specs = self._pred_specs()
                col_names, col_data = _prepare_col_data(_temporal_frame(X, self._inputs))
                result = _ext.model_predict_columns(
                    self._ptr, col_names, col_data, [s.name for s in pred_specs])
                return _maybe_squeeze(_dict_to_array(result, pred_specs), True, 1)
        except ImportError:
            pass
        arr = _coerce(_align_frame(X, self._inputs), self.n_features_in_)
        pred_specs = self._pred_specs()
        return _maybe_squeeze(self._predict_raw(arr, pred_specs), True, 1)

    def _is_string_matrix(self, X) -> bool:
        """A numpy array of str for a model with one input: a per-row list of
        tokens or items (padded with "") when 2-D, one string per row when 1-D.
        It goes in as one string tensor, which the column path cannot carry."""
        return (isinstance(X, np.ndarray) and X.dtype == object and X.ndim in (1, 2)
                and len(self._inputs) == 1)

    def _pred_specs(self) -> "List[OutputSpec]":
        """Return output specs for prediction (y_pred / role=Prediction)."""
        by_role = [s for s in self._outputs if s.role == OutputRole.Prediction]
        if by_role:
            return by_role
        by_name = [s for s in self._outputs if s.name in ("y_pred", "prediction")]
        return by_name or self._outputs[:1]

    def _prob_specs(self) -> "List[OutputSpec]":
        """Return output specs for probability (y_prob / role=Probability)."""
        by_role = [s for s in self._outputs if s.role == OutputRole.Probability]
        if by_role:
            return by_role
        by_name = [s for s in self._outputs if s.name in ("y_prob", "probability")]
        return by_name or self._outputs

    def predict_proba(
        self,
        X: Union[np.ndarray, "pd.DataFrame", "scipy.sparse.spmatrix", Tensor, list],
    ) -> np.ndarray:
        """Thread-safe probability inference (sklearn-compatible).

        Returns
        -------
        np.ndarray
            Always 2-D: shape ``(n_samples, n_outputs)``.
        """
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame) and _df_has_strings(X):
                prob_specs = self._prob_specs()
                col_names, col_data = _prepare_col_data(_temporal_frame(X, self._inputs))
                result = _ext.model_predict_columns(
                    self._ptr, col_names, col_data, [s.name for s in prob_specs])
                r = _dict_to_array(result, prob_specs)
                return r if r.ndim == 2 else r[:, np.newaxis]
        except ImportError:
            pass
        arr = _coerce(_align_frame(X, self._inputs), self.n_features_in_)
        prob_specs = self._prob_specs()
        result = self._predict_raw(arr, prob_specs)
        return result if result.ndim == 2 else result[:, np.newaxis]

    def __repr__(self) -> str:
        return (
            f"OMLEModel(n_features_in={self.n_features_in_}, "
            f"n_outputs={self.num_outputs})"
        )


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class Session:
    """Per-thread execution context — not thread-safe.

    Owns mutable execution buffers reused across :meth:`run` calls.
    Create via :meth:`Model.create_session`.
    """

    def __init__(self, ptr: int, model: Model) -> None:
        self._ptr   = ptr
        self._model = model
        self._init_fast_path()
        self._init_col_fast_path()

    def _init_fast_path(self) -> None:
        """Cache names and pre-allocate output buffers for the single-call C fast path.

        The C call takes the input at its own width (float32 or float64) and
        fills an output buffer of the prediction's dtype. It used to bind a
        float32 input and write float32 for every one-input model: a float64
        input was narrowed on the way in, every output came back as float32,
        and an INT64 output (a classifier's labels) as garbage.
        """
        self._fast_path = False
        if self._model._is_per_feature() or not self._model._inputs or not self._model._outputs:
            return
        preds = self._model._pred_specs()
        np_out = {DataType.Float32: np.float32, DataType.Float64: np.float64,
                  DataType.Int64: np.int64, DataType.Int32: np.int32}
        if len(self._model._inputs) != 1 or len(preds) != 1 or preds[0].dtype not in np_out:
            return
        self._out_np_dtype = np_out[preds[0].dtype]
        spec  = preds[0]
        shape = spec.shape
        if len(shape) >= 2 and shape[-1] > 0:
            n_out = int(shape[-1])
        elif len(shape) <= 1:
            n_out = 1
        else:
            self._fast_path = False
            return
        self._n_out_cols = n_out
        self._in_name_b  = (self._model._inputs[0].name or "input").encode()
        self._out_name_b = (spec.name or "output").encode()
        self._out_buf: Dict[int, np.ndarray] = {}
        self._fast_path  = True
        self._n_in_cols  = self._model.n_features_in_
        # predict_proba's one probability output, when it has a numeric dtype.
        self._prob_fast = None
        probs = self._model._prob_specs()
        pshape = probs[0].shape if len(probs) == 1 else []
        if len(probs) == 1 and probs[0].dtype in np_out and len(pshape) == 2 and pshape[-1] > 0:
            self._prob_fast = ((probs[0].name or "output").encode(), int(pshape[-1]),
                               np_out[probs[0].dtype])

    def _plain_array(self, X) -> bool:
        """X is a C-contiguous float32/float64 matrix of the model's width,
        which goes straight to the C call: the general input handling (pandas,
        column alignment, coercion) cost about 1 us a call, most of a one-row
        prediction on a small model."""
        return (type(X) is np.ndarray and X.ndim == 2
                and (X.dtype == np.float32 or X.dtype == np.float64)
                and X.flags.c_contiguous and X.shape[1] == self._n_in_cols)

    def _init_col_fast_path(self) -> None:
        """Cache column layout for per-feature mixed-type models (e.g. adult pipeline).

        Avoids rebuilding col_names and re-checking dtypes on every predict call.
        Uses a single combined C call (bind+run+write) instead of 4 round-trips.
        Pre-registers column schema in C++ to eliminate per-call name string building.
        """
        self._col_fast_path = False
        if not self._model._is_per_feature() or not self._model._inputs or not self._model._outputs:
            return
        # The probability output, as Model.predict_proba picks it (by role:
        # 0.6 names it <target>_prob, so matching "y_prob" missed it).
        prob_outs = self._model._prob_specs()
        if len(prob_outs) != 1:
            return
        out_spec = prob_outs[0]
        shape = out_spec.shape
        if len(shape) >= 2 and shape[-1] > 0:
            n_out = int(shape[-1])
        elif len(shape) <= 1:
            n_out = 1
        else:
            return
        # The f32 call converts its output to float32; any other output is
        # read from the session at its own dtype after the same run.
        self._col_out_f32: bool = out_spec.dtype == DataType.Float32
        self._col_out_name: str = out_spec.name or "output"
        self._col_str_mask: List[bool] = [s.dtype == DataType.String for s in self._model._inputs]
        self._col_names_list: List[str] = [s.name for s in self._model._inputs]
        self._col_out_name_b: bytes = (out_spec.name or "output").encode()
        self._col_n_out_cols: int = n_out
        self._col_out_buf: Dict[int, np.ndarray] = {}
        # Each column at its input's width: float64 inputs as float64, other
        # numeric ones as float32, matching what _build_col_data_fast passes.
        self._col_np_dtype: List[Optional[type]] = [
            None if is_str else (np.float64 if s.dtype == DataType.Float64 else np.float32)
            for is_str, s in zip(self._col_str_mask, self._model._inputs)]
        # Pre-register column schema in C++ session (eliminates per-call name
        # building), in the C API's OMLE_COL_* codes: 0 float32, 1 float64,
        # 2 string. Strings used to be registered as 1, so their pointer
        # arrays were read as doubles and every string input was garbage.
        col_types = [2 if is_str else (1 if dt is np.float64 else 0)
                     for is_str, dt in zip(self._col_str_mask, self._col_np_dtype)]
        out_name = out_spec.name or "output"
        try:
            _ext.session_register_columns(self._ptr, self._col_names_list, col_types, out_name)
            self._use_registered = True
        except Exception:
            self._use_registered = False
        self._col_fast_path = True

    def _resolve_col_positions(self, df) -> "list | None":
        """Return per-column (block_idx, pos_in_block) tuples, cached by column tuple.

        Pandas BlockManager stores same-dtype columns in 2D blocks (shape: n_cols×n_rows).
        Accessing block.values[pos_in_block] is a view — no Series/copy overhead.
        """
        try:
            cols_key = tuple(df.columns)
        except Exception:
            return None
        if cols_key == getattr(self, "_cached_col_key", None):
            return self._cached_col_positions
        try:
            mgr = df._mgr
            blocks = mgr.blocks
            # Build col_index -> (block_idx, pos_in_block) map
            col_map: dict = {}
            for bi, b in enumerate(blocks):
                for j, loc in enumerate(b.mgr_locs):
                    col_map[int(loc)] = (bi, j)
            col_to_idx = {c: i for i, c in enumerate(df.columns)}
            positions = [col_map[col_to_idx[c]] for c in self._col_names_list]
            self._cached_col_key = cols_key
            self._cached_col_positions = positions
            return positions
        except Exception:
            return None

    def _build_col_data_fast(self, df) -> list:
        """Extract column arrays via BlockManager views — avoids per-column Series creation.

        block.values has shape (n_cols_in_block, n_rows); indexing it gives a 1D view.
        Two block accesses replace 14 Series creations, dropping ~20 µs to ~1.5 µs.
        """
        col_positions = self._resolve_col_positions(df)
        if col_positions is not None:
            try:
                block_vals = [b.values for b in df._mgr.blocks]
                out = []
                for i, (bi, pos) in enumerate(col_positions):
                    v = block_vals[bi]
                    is_str = self._col_str_mask[i]
                    if isinstance(v, np.ndarray) and v.ndim == 2:
                        # A numpy block holds its columns as rows of a 2-D array.
                        col = v[pos]
                        out.append(col if is_str and col.dtype == object else
                                   np.ascontiguousarray(col, dtype=object if is_str
                                                        else self._col_np_dtype[i]))
                    elif not isinstance(v, np.ndarray) and getattr(v, "ndim", 1) == 1:
                        # An extension block (pandas 3's Arrow-backed strings,
                        # nullable dtypes) is 1-D, one column: read the array
                        # itself. Going through df[name] built a Series per
                        # column, 5 us each, most of a one-row call. (Indexing
                        # it with [pos] gave its first value: every row was
                        # scored with the first row's strings.)
                        out.append(v.to_numpy(dtype=object) if is_str else
                                   np.ascontiguousarray(
                                       v.to_numpy(dtype=self._col_np_dtype[i], na_value=np.nan)))
                    else:
                        out.append(self._column(df, self._col_names_list[i], i))
                return out
            except Exception:
                pass
        return [self._column(df, c, i) for i, c in enumerate(self._col_names_list)]

    def _column(self, df, name: str, i: int):
        """One input column as the extension reads it: an object array of
        str (None for missing) for a string input, else a numpy array."""
        s = df[name]
        if self._col_str_mask[i]:
            return s.to_numpy(dtype=object)
        return np.ascontiguousarray(s.to_numpy(), dtype=self._col_np_dtype[i])

    def _fast_predict(self, arr: np.ndarray) -> np.ndarray:
        """Single-call predict: zero-copy input view, direct-write output buffer."""
        n = arr.shape[0]
        if n not in self._out_buf:
            self._out_buf[n] = np.empty((n, self._n_out_cols), dtype=self._out_np_dtype)
        out = self._out_buf[n]
        if arr.dtype not in (np.float32, np.float64):
            arr = arr.astype(np.float32)
        _ext.session_predict_into(self._ptr, self._in_name_b, np.ascontiguousarray(arr),
                                  self._out_name_b, out)
        # A copy: the buffer is reused by the next call of the same size, which
        # used to overwrite the array an earlier call had returned.
        return out.copy()

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _ext.free_session(self._ptr)
            self._ptr = None

    @property
    def num_inputs(self) -> int:
        return _ext.session_num_inputs(self._ptr)

    @property
    def num_outputs(self) -> int:
        return _ext.session_num_outputs(self._ptr)

    def predict(
        self,
        X: Union[np.ndarray, "pd.DataFrame", "scipy.sparse.spmatrix", Tensor, list],
    ) -> np.ndarray:
        """Single-threaded inference — sklearn-compatible, not thread-safe.

        Returns
        -------
        np.ndarray
            Shape ``(n_samples,)`` for single-output, ``(n_samples, n_outputs)``
            for multi-output.
        """
        if self._fast_path and self._plain_array(X):
            out = np.empty((X.shape[0], self._n_out_cols), dtype=self._out_np_dtype)
            _ext.session_predict_into(self._ptr, self._in_name_b, X, self._out_name_b, out)
            return out[:, 0] if self._n_out_cols == 1 else out
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame) and _df_has_strings(X):
                pred_specs = self._model._pred_specs()
                col_names, col_data = _prepare_col_data(X)
                _ext.session_bind_columns(self._ptr, col_names, col_data)
                _ext.session_run(self._ptr)
                cols = [_ext.tensor_read(_ext.session_get_output(self._ptr, s.name))
                        for s in pred_specs]
                result = np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]
                return _maybe_squeeze(result, True, 1)
        except ImportError:
            pass
        arr = _coerce(_align_frame(X, self._model._inputs), self._model.n_features_in_)
        if self._fast_path:
            return _maybe_squeeze(self._fast_predict(arr), True, 1)
        in_name = self._model.inputs[0].name if self._model.inputs else "input"
        pred_specs = self._model._pred_specs()
        result = _session_run_array(self._ptr, arr, pred_specs, in_name, self._model._inputs)
        return _maybe_squeeze(result, True, 1)

    def predict_proba(
        self,
        X: Union[np.ndarray, "pd.DataFrame", "scipy.sparse.spmatrix", Tensor, list],
    ) -> np.ndarray:
        """Single-threaded probability inference — always returns 2-D array."""
        if self._fast_path and self._prob_fast is not None and self._plain_array(X):
            name_b, n_cols, dt = self._prob_fast
            out = np.empty((X.shape[0], n_cols), dtype=dt)
            _ext.session_predict_into(self._ptr, self._in_name_b, X, name_b, out)
            return out
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame):
                if self._col_fast_path and self._use_registered and not self._col_out_f32:
                    _ext.session_run_registered(self._ptr, self._build_col_data_fast(X))
                    out = _ext.tensor_read(_ext.session_get_output(self._ptr, self._col_out_name))
                    return out if out.ndim == 2 else out[:, np.newaxis]
                if self._col_fast_path and (self._use_registered or self._col_out_f32):
                    n = len(X)
                    if n not in self._col_out_buf:
                        self._col_out_buf[n] = np.empty(
                            (n, self._col_n_out_cols), dtype=np.float32)
                    out = self._col_out_buf[n]
                    col_data = self._build_col_data_fast(X)
                    if self._use_registered:
                        _ext.session_predict_registered_f32(self._ptr, col_data, out)
                    else:
                        _ext.session_predict_columns_f32(
                            self._ptr, self._col_names_list, col_data,
                            self._col_out_name_b, out)
                    out = out.copy()  # the buffer is reused by the next call
                    return out if out.ndim == 2 else out[:, np.newaxis]
                if _df_has_strings(X):
                    prob_specs = self._model._prob_specs()
                    col_names, col_data = _prepare_col_data(X)
                    _ext.session_bind_columns(self._ptr, col_names, col_data)
                    _ext.session_run(self._ptr)
                    cols = [_ext.tensor_read(_ext.session_get_output(self._ptr, s.name))
                            for s in prob_specs]
                    result = np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]
                    return result if result.ndim == 2 else result[:, np.newaxis]
        except ImportError:
            pass
        arr = _coerce(_align_frame(X, self._model._inputs), self._model.n_features_in_)
        in_name = self._model.inputs[0].name if self._model.inputs else "input"
        prob_specs = self._model._prob_specs()
        result = _session_run_array(self._ptr, arr, prob_specs, in_name, self._model._inputs)
        return result if result.ndim == 2 else result[:, np.newaxis]

    def run(
        self,
        X: Union[np.ndarray, "pd.DataFrame", Tensor, list],
        *,
        squeeze: bool = True,
    ) -> Tensor:
        """Run inference and return a :class:`Tensor` (omle-native API).

        Parameters
        ----------
        X : array-like or Tensor
        squeeze : bool
            When True and single-output, return shape ``(n_samples,)``.
        """
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame) and _df_has_strings(X):
                col_names, col_data = _prepare_col_data(X)
                _ext.session_bind_columns(self._ptr, col_names, col_data)
                _ext.session_run(self._ptr)
                cols = [_ext.tensor_read(_ext.session_get_output(self._ptr, s.name))
                        for s in self._model.outputs]
                result = np.concatenate(cols, axis=1) if len(cols) > 1 else cols[0]
                result = _maybe_squeeze(result, squeeze, self._model.num_outputs)
                name = self._model.outputs[0].name if self._model.outputs else "output"
                t = object.__new__(Tensor)
                t._arr  = result
                t.name  = name
                t.dtype = DataType.Float32
                return t
        except ImportError:
            pass
        arr     = _coerce(_align_frame(X, self._model._inputs), self._model.n_features_in_)
        in_name = self._model.inputs[0].name if self._model.inputs else "input"
        result  = _session_run_array(self._ptr, arr, self._model.outputs, in_name,
                                      self._model._inputs)
        result  = _maybe_squeeze(result, squeeze, self._model.num_outputs)
        name    = self._model.outputs[0].name if self._model.outputs else "output"
        t = object.__new__(Tensor)
        t._arr  = result
        t.name  = name
        t.dtype = DataType.Float32
        return t

    def __repr__(self) -> str:
        return f"<omle_runtime.Session features={self.num_inputs} outputs={self.num_outputs}>"


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

def load(path: str, *, n_threads: int = 1, min_parallel_rows: int = 64) -> Model:
    """Load an OMLE model from a .omle file.

    Parameters
    ----------
    path : str
        Path to the protobuf binary model file.
    n_threads : int
        Worker threads for ``model.predict()`` (0 = auto).
    min_parallel_rows : int
        Minimum rows per thread before parallelism activates; a batch is split
        only once it holds ``n_threads * min_parallel_rows`` rows.
    """
    return Model.load(path, n_threads=n_threads, min_parallel_rows=min_parallel_rows)


def load_bytes(data: bytes, *, n_threads: int = 1, min_parallel_rows: int = 64) -> Model:
    """Load an OMLE model from a bytes object."""
    return Model.load_bytes(data, n_threads=n_threads, min_parallel_rows=min_parallel_rows)


__all__ = [
    "FORMAT_VERSION",
    "RowError",
    "RowErrorReport",
    "Tensor",
    "Model",
    "Session",
    "InputSpec",
    "OutputSpec",
    "DataType",
    "OutputRole",
    "load",
    "load_bytes",
]
