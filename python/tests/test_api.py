"""
Tests for the omle_runtime Python API (pybind11 extension module).

Run with:
    cd python && python3 -m pytest tests/ -v
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import omle_runtime as omr
from omle_runtime import (
    DataType,
    InputSpec,
    Model,
    OutputRole,
    OutputSpec,
    Session,
    Tensor,
    load_bytes,
)


# ===========================================================================
# Tensor
# ===========================================================================


class TestTensor:
    def test_2d_shape(self):
        t = Tensor([[1.0, 2.0], [3.0, 4.0]])
        assert t.shape == (2, 2)
        assert t.n_rows == 2
        assert t.n_cols == 2

    def test_dtype_always_float32(self):
        t = Tensor(np.array([[1.0]], dtype=np.float64))
        assert t.numpy().dtype == np.float32

    def test_1d_input(self):
        t = Tensor([1.0, 2.0, 3.0])
        assert t.shape == (3,)
        assert t.n_rows == 3
        assert t.n_cols == 1

    def test_name_attribute(self):
        t = Tensor([[1.0]], name="score")
        assert t.name == "score"

    def test_default_dtype_field(self):
        t = Tensor([[1.0]])
        assert t.dtype == DataType.Float32

    def test_pandas_input(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        t = Tensor(df)
        assert t.shape == (2, 2)

    def test_3d_raises(self):
        with pytest.raises(ValueError, match="2-D"):
            Tensor(np.zeros((2, 2, 2)))

    def test_numpy_roundtrip(self):
        arr = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
        t = Tensor(arr)
        np.testing.assert_array_equal(t.numpy(), arr)

    def test_repr_contains_name_and_shape(self):
        t = Tensor([[1.0, 2.0]], name="feat")
        r = repr(t)
        assert "feat" in r
        assert "shape" in r


# ===========================================================================
# Model loading
# ===========================================================================


class TestLoad:
    @pytest.mark.parametrize("from_file", [False, True])
    def test_pickle_roundtrip(self, model_bytes_2f, tmp_path, from_file):
        path = tmp_path / "model.omle"
        path.write_bytes(model_bytes_2f)
        model = omr.load(path, n_threads=2, min_parallel_rows=8) if from_file else (
            load_bytes(model_bytes_2f, n_threads=2, min_parallel_rows=8)
        )
        restored = pickle.loads(pickle.dumps(model))
        assert restored._ptr != model._ptr
        assert (restored._n_threads, restored._min_parallel_rows) == (2, 8)
        np.testing.assert_allclose(restored.predict([[0.0, 1.0]]), model.predict([[0.0, 1.0]]))

    def test_joblib_roundtrip(self, model_bytes_2f, tmp_path):
        joblib = pytest.importorskip("joblib")
        model = load_bytes(model_bytes_2f)
        path = tmp_path / "model.joblib"
        joblib.dump(model, path)
        restored = joblib.load(path)
        np.testing.assert_allclose(restored.predict([[1.0, 1.0]]), model.predict([[1.0, 1.0]]))

    def test_load_bytes_returns_model(self, model_bytes_2f):
        m = load_bytes(model_bytes_2f)
        assert isinstance(m, Model)

    def test_load_bytes_helper(self, model_bytes_2f):
        m = omr.load_bytes(model_bytes_2f)
        assert isinstance(m, Model)

    def test_load_file(self, model_bytes_2f, tmp_path):
        pb_file = tmp_path / "model.omle"
        pb_file.write_bytes(model_bytes_2f)
        m = omr.load(str(pb_file))
        assert isinstance(m, Model)

    def test_load_bytes_invalid_raises(self):
        with pytest.raises(RuntimeError):
            load_bytes(b"not protobuf")

    def test_load_file_missing_raises(self):
        # FileNotFoundError, not RuntimeError. load() opens the file in Python
        # now — that is what lets a Model carry its own bytes and be pickled —
        # so a missing path surfaces as the ordinary OSError subclass, with
        # errno and filename attached, rather than whatever the extension
        # raised. Corrupt contents still come back as RuntimeError from the
        # loader below; the two failures are genuinely different.
        with pytest.raises(FileNotFoundError):
            omr.load("/nonexistent/does_not_exist.omle")

    def test_load_directory_raises(self):
        # Same path, different errno: an OSError subclass either way, so
        # `except OSError` catches both.
        with pytest.raises(OSError):
            omr.load("/tmp")

    def test_multiple_loads_are_independent(self, model_bytes_2f):
        m1 = load_bytes(model_bytes_2f)
        m2 = load_bytes(model_bytes_2f)
        assert m1 is not m2
        assert m1.n_features_in_ == m2.n_features_in_


# ===========================================================================
# Model schema
# ===========================================================================


class TestModelSchema:
    def test_n_features_in_(self, model):
        assert model.n_features_in_ == 2

    def test_feature_names_in_(self, model):
        assert list(model.feature_names_in_) == ["X"]

    def test_num_inputs(self, model):
        assert model.num_inputs == 1

    def test_num_outputs(self, model):
        assert model.num_outputs == 1

    def test_inputs_types(self, model):
        assert all(isinstance(s, InputSpec) for s in model.inputs)

    def test_inputs_names(self, model):
        assert [s.name for s in model.inputs] == ["X"]

    def test_outputs_types(self, model):
        assert all(isinstance(s, OutputSpec) for s in model.outputs)

    def test_outputs_names(self, model):
        assert model.outputs[0].name == "score"

    def test_repr(self, model):
        r = repr(model)
        assert "2" in r
        assert "1" in r


# ===========================================================================
# Numerical correctness
# ===========================================================================


class TestNumerical:
    def test_stump_left_branch(self, model):
        # feat0 < 0.5 → +2.0
        X = np.array([[0.0, 99.0]], dtype=np.float32)
        np.testing.assert_allclose(model.predict(X), [2.0], rtol=1e-5)

    def test_stump_right_branch(self, model):
        # feat0 >= 0.5 → −2.0
        X = np.array([[1.0, 99.0]], dtype=np.float32)
        np.testing.assert_allclose(model.predict(X), [-2.0], rtol=1e-5)

    def test_boundary_is_strict_less_than(self, model):
        # LESS_THAN is strict; 0.5 goes to the right branch → −2.0
        X = np.array([[0.5, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(model.predict(X), [-2.0], rtol=1e-5)

    def test_feat1_is_ignored(self, model):
        # Only feat0 matters; varying feat1 should not change the result
        for f1 in [-100.0, 0.0, 100.0]:
            X = np.array([[0.1, f1]], dtype=np.float32)
            np.testing.assert_allclose(model.predict(X), [2.0], rtol=1e-5)

    def test_batch_correctness(self, model):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((500, 2)).astype(np.float32)
        out = model.predict(X)
        expected = np.where(X[:, 0] < 0.5, 2.0, -2.0)
        np.testing.assert_allclose(out, expected, rtol=1e-5)


# ===========================================================================
# predict / predict_proba shapes
# ===========================================================================


class TestShapes:
    def test_predict_single_output_is_1d(self, model):
        X = np.ones((5, 2), dtype=np.float32)
        out = model.predict(X)
        assert out.ndim == 1
        assert out.shape == (5,)

    def test_predict_proba_always_2d(self, model):
        X = np.ones((5, 2), dtype=np.float32)
        out = model.predict_proba(X)
        assert out.ndim == 2
        assert out.shape == (5, 1)

    def test_predict_single_row(self, model):
        X = np.array([[0.1, 0.0]], dtype=np.float32)
        out = model.predict(X)
        assert out.shape == (1,)
        np.testing.assert_allclose(out, [2.0], rtol=1e-5)

    def test_predict_proba_single_row(self, model):
        X = np.array([[0.1, 0.0]], dtype=np.float32)
        out = model.predict_proba(X)
        assert out.shape == (1, 1)
        np.testing.assert_allclose(out[0, 0], 2.0, rtol=1e-5)


# ===========================================================================
# Input coercion
# ===========================================================================


class TestCoercion:
    def test_float64_array(self, model):
        X = np.array([[0.1, 0.0], [0.9, 0.0]], dtype=np.float64)
        out = model.predict(X)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_int_array(self, model):
        X = np.array([[0, 0], [1, 0]], dtype=np.int32)
        out = model.predict(X)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_list_of_lists(self, model):
        out = model.predict([[0.1, 0.0], [0.9, 0.0]])
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_1d_treated_as_single_sample(self, model):
        X = np.array([0.1, 0.0], dtype=np.float32)
        out = model.predict(X)
        assert out.shape == (1,)
        np.testing.assert_allclose(out, [2.0], rtol=1e-5)

    def test_pandas_dataframe(self, model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"f0": [0.1, 0.9], "f1": [0.0, 0.0]})
        out = model.predict(df)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_scipy_sparse_csr(self, model):
        sp = pytest.importorskip("scipy.sparse")
        X = sp.csr_matrix(np.array([[0.1, 0.0], [0.9, 0.0]], dtype=np.float32))
        out = model.predict(X)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_tensor_input(self, model):
        t = Tensor([[0.1, 0.0], [0.9, 0.0]])
        out = model.predict(t)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_wrong_feature_count_raises(self, model):
        X = np.ones((3, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="feature"):
            model.predict(X)

    def test_3d_array_raises(self, model):
        X = np.ones((2, 2, 2), dtype=np.float32)
        with pytest.raises(ValueError):
            model.predict(X)


# ===========================================================================
# sklearn estimator protocol
# ===========================================================================


class TestSklearnProtocol:
    def test_get_params_returns_dict(self, model):
        assert isinstance(model.get_params(), dict)

    def test_get_params_deep(self, model):
        assert isinstance(model.get_params(deep=True), dict)

    def test_set_params_returns_self(self, model):
        assert model.set_params() is model

    def test_fit_returns_self(self, model):
        X = np.ones((3, 2), dtype=np.float32)
        assert model.fit(X) is model

    def test_fit_with_y_ignored(self, model):
        X = np.ones((3, 2), dtype=np.float32)
        y = np.array([0, 1, 0])
        assert model.fit(X, y) is model

    def test_fit_validates_wrong_features(self, model):
        X = np.ones((3, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="feature"):
            model.fit(X)

    def test_pipeline(self, model):
        sklearn = pytest.importorskip("sklearn")
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        X = np.array([[0.1, 0.0], [0.9, 0.0], [-0.5, 1.0]], dtype=np.float64)
        pipe.fit(X)
        out = pipe.predict(X)
        assert out.shape == (3,)
        assert out.dtype == np.float32

    # sklearn >= 1.6 reads every estimator's tags through __sklearn_tags__;
    # without it Pipeline.fit above raised AttributeError. CI did not install
    # sklearn, so test_pipeline skipped there and the failure went unnoticed.

    def test_sklearn_tags(self, model):
        pytest.importorskip("sklearn", minversion="1.6")
        from sklearn.utils import get_tags

        tags = get_tags(model)
        assert tags.requires_fit is False
        assert tags.target_tags.required is False
        # No probability output: a prediction could be a regression or a
        # cluster id, so the type is left unset rather than guessed.
        assert tags.estimator_type is None
        assert tags.input_tags.string and tags.input_tags.allow_nan

    def test_sklearn_tags_classifier(self):
        pytest.importorskip("sklearn", minversion="1.6")
        from omle.ir.enums import OutputRole as IrRole
        from sklearn.base import is_classifier
        from sklearn.utils import get_tags

        from conftest import make_model_bytes
        m = omr.load_bytes(make_model_bytes(
            2, [(0, 0.5, 0.2, 0.8)], output_role=IrRole.PROBABILITY))
        assert get_tags(m).estimator_type == "classifier"
        assert is_classifier(m)

    def test_usable_without_fit(self, model):
        pytest.importorskip("sklearn", minversion="1.6")
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(model)  # raises NotFittedError if sklearn disagrees


# ===========================================================================
# Session
# ===========================================================================


class TestSession:
    def test_create_returns_session(self, model):
        assert isinstance(model.create_session(), Session)

    def test_repr(self, model):
        s = model.create_session()
        assert "Session" in repr(s)

    def test_num_outputs(self, model):
        s = model.create_session()
        assert s.num_outputs == 1

    def test_predict_correctness(self, model):
        s = model.create_session()
        X = np.array([[0.1, 0.0], [0.9, 0.0]], dtype=np.float32)
        out = s.predict(X)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_predict_1d_output_for_single_output(self, model):
        s = model.create_session()
        X = np.ones((4, 2), dtype=np.float32)
        out = s.predict(X)
        assert out.ndim == 1
        assert out.shape == (4,)

    def test_predict_proba_always_2d(self, model):
        s = model.create_session()
        X = np.ones((4, 2), dtype=np.float32)
        out = s.predict_proba(X)
        assert out.ndim == 2
        assert out.shape == (4, 1)

    def test_run_returns_tensor(self, model):
        s = model.create_session()
        X = np.array([[0.1, 0.0]], dtype=np.float32)
        t = s.run(X)
        assert isinstance(t, Tensor)

    def test_run_tensor_name(self, model):
        s = model.create_session()
        t = s.run(np.array([[0.1, 0.0]], dtype=np.float32))
        assert t.name == "score"

    def test_run_tensor_value(self, model):
        s = model.create_session()
        t = s.run(np.array([[0.1, 0.0]], dtype=np.float32))
        np.testing.assert_allclose(t.numpy().ravel(), [2.0], rtol=1e-5)

    def test_run_squeeze_false_is_2d(self, model):
        s = model.create_session()
        t = s.run(np.array([[0.1, 0.0]], dtype=np.float32), squeeze=False)
        assert t.numpy().ndim == 2

    def test_reuse_across_calls(self, model):
        s = model.create_session()
        cases = [(0.1, 2.0), (0.9, -2.0), (0.2, 2.0), (0.8, -2.0)]
        for feat0, expected in cases:
            X = np.array([[feat0, 0.0]], dtype=np.float32)
            out = s.predict(X)
            np.testing.assert_allclose(out, [expected], rtol=1e-5)

    def test_session_matches_model_predict(self, model):
        s = model.create_session()
        rng = np.random.default_rng(7)
        X = rng.standard_normal((50, 2)).astype(np.float32)
        np.testing.assert_allclose(s.predict(X), model.predict(X), rtol=1e-5)

    def test_session_coercion_list(self, model):
        s = model.create_session()
        out = s.predict([[0.1, 0.0], [0.9, 0.0]])
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_session_coercion_pandas(self, model):
        pd = pytest.importorskip("pandas")
        s = model.create_session()
        df = pd.DataFrame({"f0": [0.1, 0.9], "f1": [0.0, 0.0]})
        out = s.predict(df)
        np.testing.assert_allclose(out, [2.0, -2.0], rtol=1e-5)

    def test_session_wrong_features_raises(self, model):
        s = model.create_session()
        X = np.ones((2, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="feature"):
            s.predict(X)

    def test_independent_sessions_same_result(self, model):
        s1 = model.create_session()
        s2 = model.create_session()
        X = np.array([[0.1, 0.0], [0.9, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(s1.predict(X), s2.predict(X), rtol=1e-5)


# ===========================================================================
# Mixed-type DataFrame (string + numeric columns)
# ===========================================================================


class TestStringDataFrame:
    """String-only DataFrame routed through a LabelEncoder model."""

    def test_predict_string_df(self, label_encoder_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"category": ["A", "C", "B"]})
        out = label_encoder_model.predict(df)
        # A→0, C→2, B→1
        np.testing.assert_allclose(out, [0.0, 2.0, 1.0], rtol=1e-5)

    def test_predict_output_shape(self, label_encoder_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"category": ["A", "B", "C", "A"]})
        out = label_encoder_model.predict(df)
        assert out.shape == (4,)

    def test_session_predict_string_df(self, label_encoder_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"category": ["B", "A", "C"]})
        s = label_encoder_model.create_session()
        out = s.predict(df)
        # B→1, A→0, C→2
        np.testing.assert_allclose(out, [1.0, 0.0, 2.0], rtol=1e-5)

    def test_session_run_returns_tensor(self, label_encoder_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"category": ["A"]})
        s = label_encoder_model.create_session()
        t = s.run(df)
        assert isinstance(t, Tensor)
        np.testing.assert_allclose(t.numpy().ravel(), [0.0], rtol=1e-5)

    def test_unknown_label_gives_nan(self, label_encoder_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"category": ["Z"]})
        out = label_encoder_model.predict(df)
        assert np.isnan(out[0])


class TestMixedDataFrame:
    """DataFrame with both numeric and string columns dispatched per-column."""

    def test_predict_mixed_df(self, mixed_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"age": [25.0, 40.0, 55.0], "category": ["low", "high", "med"]})
        out = mixed_model.predict(df)
        # low→0, high→2, med→1
        np.testing.assert_allclose(out, [0.0, 2.0, 1.0], rtol=1e-5)

    def test_predict_output_shape(self, mixed_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"age": [1.0, 2.0], "category": ["low", "med"]})
        out = mixed_model.predict(df)
        assert out.shape == (2,)

    def test_session_predict_mixed_df(self, mixed_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"age": [10.0, 20.0], "category": ["high", "low"]})
        s = mixed_model.create_session()
        out = s.predict(df)
        # high→2, low→0
        np.testing.assert_allclose(out, [2.0, 0.0], rtol=1e-5)

    def test_session_run_mixed_df(self, mixed_model):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"age": [5.0], "category": ["med"]})
        s = mixed_model.create_session()
        t = s.run(df)
        assert isinstance(t, Tensor)
        np.testing.assert_allclose(t.numpy().ravel(), [1.0], rtol=1e-5)

    def test_reuse_session_across_mixed_calls(self, mixed_model):
        pd = pytest.importorskip("pandas")
        s = mixed_model.create_session()
        cases = [("low", 0.0), ("med", 1.0), ("high", 2.0)]
        for cat, expected in cases:
            df = pd.DataFrame({"age": [0.0], "category": [cat]})
            out = s.predict(df)
            np.testing.assert_allclose(out, [expected], rtol=1e-5)

    def test_object_dtype_column_read_only(self, mixed_model):
        # pandas 3 (Copy-on-Write) hands out a read-only view for an
        # object-dtype column; the extension must not ask for write access.
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"age": [25.0, 40.0, 55.0],
                           "category": pd.Series(["low", "high", "med"], dtype=object)})
        np.testing.assert_allclose(mixed_model.predict(df), [0.0, 2.0, 1.0], rtol=1e-5)
        s = mixed_model.create_session()
        np.testing.assert_allclose(s.predict(df), [0.0, 2.0, 1.0], rtol=1e-5)


# ===========================================================================
# Zero-row batches
# ===========================================================================
# The native layer used to return no outputs for an empty batch, so predict
# raised IndexError and a session reported "output not found".

class TestZeroRows:
    def test_predict(self, model):
        out = model.predict(np.zeros((0, 2), dtype=np.float32))
        assert out.shape == (0,)

    def test_predict_proba(self, model):
        out = model.predict_proba(np.zeros((0, 2), dtype=np.float32))
        assert out.shape[0] == 0

    def test_session(self, model):
        out = model.create_session().predict(np.zeros((0, 2), dtype=np.float32))
        assert out.shape == (0,)

    def test_mixed_dataframe(self, mixed_model):
        pd = pytest.importorskip("pandas")
        X = pd.DataFrame({"category": pd.Series([], dtype=object),
                          "age": pd.Series([], dtype="float32")})
        assert mixed_model.predict(X).shape == (0,)


# ===========================================================================
# String outputs
# ===========================================================================
# The extension read every non-numeric output as float32 bytes, so a string
# output (Spark's IndexToString labels, tokenizer output) came back as garbage
# numbers.

def test_string_output_is_returned_as_strings():
    from omle.ir.enums import DataType
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.tensor import Tensor as IRTensor
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    import omle

    node = Node(domain="omle.feature", op="MapValues",
                inputs=[NodeInput(name=NameRef("i"))],
                outputs=[NodeOutput(name="label")],
                attributes=[
                    omle.Attribute(name="keys", tensor=IRTensor(
                        type=TensorType(dtype=DataType.FLOAT64, shape=[3]),
                        float64_data=[0.0, 1.0, 2.0])),
                    omle.Attribute(name="values", tensor=IRTensor(
                        type=TensorType(dtype=DataType.STRING, shape=[3]),
                        string_data=["cat", "dog", "bird"])),
                ])
    model = OMLEModel(
        inputs=[InputSpec(name="i", type=TensorType(dtype=DataType.FLOAT64, shape=[-1]))],
        outputs=[OutputSpec(name="label")], nodes=[node])
    m = omr.load_bytes(ir_to_bytes(model))
    from omle_runtime import _ext
    out = _ext.model_predict(m._ptr, {"i": np.array([[2.0], [0.0], [7.0]])}, ["label"])["label"]
    assert out.dtype == object
    # No label and no default_value: None, a missing string (it was "").
    assert out.ravel().tolist() == ["bird", "cat", None]


def test_string_matrix_input_goes_in_whole():
    """A 2-D str array (one row's items, padded with "") is one string tensor.
    The column entry point carries 1-D string columns only, and read such an
    array as its first len(rows) cells."""
    from omle.ir.enums import DataType
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    import omle

    # Rules: {a} -> c, {a, b} -> d, {b} -> a.
    node = Node(domain="omle.ml", op="AssociationRules",
                inputs=[NodeInput(name=NameRef("items"))],
                outputs=[NodeOutput(name="prediction",
                                    type=TensorType(dtype=DataType.STRING, shape=[-1, 3]))],
                attributes=[
                    omle.Attribute(name="antecedents", strings=["a", "a", "b", "b"]),
                    omle.Attribute(name="antecedent_offsets", ints=[0, 1, 3, 4]),
                    omle.Attribute(name="consequents", strings=["c", "d", "a"]),
                    omle.Attribute(name="consequent_offsets", ints=[0, 1, 2, 3]),
                ])
    model = OMLEModel(
        inputs=[InputSpec(name="items", type=TensorType(dtype=DataType.STRING, shape=[-1, -1]))],
        outputs=[OutputSpec(name="prediction")], nodes=[node])
    m = omr.load_bytes(ir_to_bytes(model))
    items = np.array([["a", "b"], ["b", ""], ["", ""]], dtype=object)
    assert m.predict(items).tolist() == [["c", "d", ""], ["a", "", ""], ["", "", ""]]


# ===========================================================================
# String expressions in Derive
# ===========================================================================
# The expression evaluator worked on doubles only and returned NaN for every
# string function and string column, so SQL string expressions never worked.

def _derive_model(expr, out_dtype):
    from omle.ir.enums import DataType
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    import omle
    node = Node(domain="omle.core", op="Derive", inputs=[NodeInput(name=NameRef("s"))],
                outputs=[NodeOutput(name="o", type=TensorType(dtype=out_dtype, shape=[-1]))],
                attributes=[omle.Attribute(name="expr", expr=expr)])
    model = OMLEModel(
        inputs=[InputSpec(name="s", type=TensorType(dtype=DataType.STRING, shape=[-1]))],
        outputs=[OutputSpec(name="o")], nodes=[node])
    return omr.load_bytes(ir_to_bytes(model))


def _run_strings(m, values):
    from omle_runtime import _ext
    return _ext.model_predict_columns(m._ptr, ["s"], [np.array(values, dtype=object)],
                                      ["o"])["o"].ravel().tolist()


def test_derive_string_expressions():
    from omle.ir.enums import DataType
    from omle.ir.expression import Expression as E
    from omle.ir.types import Scalar
    s = E.from_ref("s")
    lit = lambda v: E.from_literal(Scalar.string(v))  # noqa: E731
    num = lambda v: E.from_literal(Scalar.int(v))  # noqa: E731
    values = ["Hello", " ab ", "ünïcode", ""]
    cases = [
        (E.from_apply("omle.functions.upper", E.from_apply("omle.functions.concat", s, lit("!"))),
         DataType.STRING, ["HELLO!", " AB !", "ÜNÏCODE!", "!"]),   # full Unicode, as Spark
        (E.from_apply("omle.functions.trim", s), DataType.STRING, ["Hello", "ab", "ünïcode", ""]),
        (E.from_apply("omle.functions.substring", s, num(2), num(3)), DataType.STRING,
         ["llo", "b ", "ïco", ""]),                       # 0-based, characters not bytes
        (E.from_apply("omle.functions.replace", s, lit("l"), lit("L")), DataType.STRING,
         ["HeLLo", " ab ", "ünïcode", ""]),
        (E.from_apply("omle.functions.length", s), DataType.FLOAT64, [5, 4, 7, 0]),
        (E.from_apply("omle.functions.if",
                      E.from_apply("omle.functions.equal", s, lit("Hello")), num(1), num(0)),
         DataType.FLOAT64, [1, 0, 0, 0]),
    ]
    for expr, dtype, want in cases:
        got = _run_strings(_derive_model(expr, dtype), values)
        if dtype == DataType.STRING:
            assert got == want
        else:
            np.testing.assert_allclose(np.asarray(got, dtype=float), want)


# ===========================================================================
# DataFrame columns are matched to inputs by name
# ===========================================================================
# A numeric DataFrame was turned into a matrix by position, so a frame whose
# columns came in a different order than the model's named inputs silently
# predicted from the wrong columns.

def _two_input_model():
    from omle.ir.bodies import TreeEnsemble
    from omle.ir.enums import DataType, PostTransform, TreeAggregation
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    from conftest import _make_stump
    te = TreeEnsemble(aggregation=TreeAggregation.SUM, post_transform=PostTransform.IDENTITY,
                      trees=[_make_stump(0, 0.5, 1.0, -1.0)])   # reads input "first" only
    node = Node(domain="omle.ml", op="TreeEnsemble",
                inputs=[NodeInput(name=NameRef("first")), NodeInput(name=NameRef("second"))],
                outputs=[NodeOutput(name="score")], tree_ensemble=te)
    spec = lambda n: InputSpec(name=n, type=TensorType(dtype=DataType.FLOAT32, shape=[-1]))  # noqa: E731
    return omr.load_bytes(ir_to_bytes(OMLEModel(
        inputs=[spec("first"), spec("second")], outputs=[OutputSpec(name="score")],
        nodes=[node])))


def test_dataframe_columns_matched_by_name():
    pd = pytest.importorskip("pandas")
    m = _two_input_model()
    in_order = pd.DataFrame({"first": [0.1, 0.9], "second": [0.9, 0.1]})
    reordered = in_order[["second", "first"]]
    np.testing.assert_array_equal(m.predict(reordered), m.predict(in_order))
    np.testing.assert_array_equal(m.predict(in_order), [1.0, -1.0])
    np.testing.assert_array_equal(m.create_session().predict(reordered), [1.0, -1.0])


def test_dataframe_missing_an_input_raises():
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="missing model input"):
        _two_input_model().predict(pd.DataFrame({"first": [0.1], "other": [0.2]}))


def _named_matrix_model():
    """X [N, 2] whose features name its columns first, second; the stump
    reads column 0 (first)."""
    from omle.ir.bodies import TreeEnsemble
    from omle.ir.enums import DataType, PostTransform, TreeAggregation
    from omle.ir.interface import Feature, InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    from conftest import _make_stump
    te = TreeEnsemble(aggregation=TreeAggregation.SUM, post_transform=PostTransform.IDENTITY,
                      trees=[_make_stump(0, 0.5, 1.0, -1.0)])
    node = Node(domain="omle.ml", op="TreeEnsemble", inputs=[NodeInput(name=NameRef("X"))],
                outputs=[NodeOutput(name="score")], tree_ensemble=te)
    x = InputSpec(name="X", type=TensorType(dtype=DataType.FLOAT32, shape=[-1, 2]),
                  features=[Feature(name="first", index=0), Feature(name="second", index=1)])
    return omr.load_bytes(ir_to_bytes(OMLEModel(
        inputs=[x], outputs=[OutputSpec(name="score")], nodes=[node])))


def test_input_feature_names():
    assert _named_matrix_model().inputs[0].feature_names == ["first", "second"]
    assert _two_input_model().inputs[0].feature_names == []   # an [N] input


def test_dataframe_columns_matched_to_feature_names():
    """A frame holding every column a matrix input's features name is read in
    the features' order, not by position."""
    pd = pytest.importorskip("pandas")
    m = _named_matrix_model()
    in_order = pd.DataFrame({"first": [0.1, 0.9], "second": [0.9, 0.1]})
    reordered = in_order[["second", "first"]]
    np.testing.assert_array_equal(m.predict(in_order), [1.0, -1.0])
    np.testing.assert_array_equal(m.predict(reordered), [1.0, -1.0])
    np.testing.assert_array_equal(m.create_session().predict(reordered), [1.0, -1.0])
    # Without every named column the frame is read by position, as before.
    other = pd.DataFrame({"a": [0.1, 0.9], "b": [0.9, 0.1]})
    np.testing.assert_array_equal(m.predict(other), [1.0, -1.0])


# ===========================================================================
# Precision follows the model, not the caller's array
# ===========================================================================
# The spec: supplied data is converted to the InputSpec's dtype, so a float32
# array fed to a FLOAT64 model is computed in float64 (it used to drop the
# whole model to float32), and float64 data fed to a FLOAT32 model in float32.

def _centering_model(dtype, const=None):
    import omle
    from omle.ir.enums import DataType
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.tensor import Tensor as IRTensor
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    const = DataType.FLOAT64 if const is None else const
    key = "float64_data" if const == DataType.FLOAT64 else "float32_data"
    node = Node(domain="omle.feature", op="StandardScaler", inputs=[NodeInput(name=NameRef("x"))],
                outputs=[NodeOutput(name="y")], attributes=[
                    omle.Attribute(name="mean", tensor=IRTensor(
                        type=TensorType(dtype=const, shape=[1]), **{key: [1e-9]})),
                    omle.Attribute(name="scale", tensor=IRTensor(
                        type=TensorType(dtype=const, shape=[1]), **{key: [1.0]}))])
    model = OMLEModel(inputs=[InputSpec(name="x", type=TensorType(dtype=dtype, shape=[-1, 1]))],
                      outputs=[OutputSpec(name="y")], nodes=[node])
    return omr.load_bytes(ir_to_bytes(model))


def test_float64_model_computes_in_float64_whatever_the_array():
    from omle.ir.enums import DataType
    m = _centering_model(DataType.FLOAT64)
    for arr in (np.array([[1.0]], np.float32), np.array([[1.0]], np.float64)):
        assert np.asarray(m.predict(arr), float).ravel()[0] == 1.0 - 1e-9


def test_float32_model_computes_at_its_constants_precision_whatever_the_array():
    # Format 0.6.2: the FLOAT64 mean widens float32 data, so 1 - 1e-9 is kept;
    # a FLOAT32 mean makes it compute in float32, where 1 - 1e-9 rounds to 1.
    from omle.ir.enums import DataType
    for const, want in ((DataType.FLOAT64, 1.0 - 1e-9), (DataType.FLOAT32, 1.0)):
        m = _centering_model(DataType.FLOAT32, const)
        for arr in (np.array([[1.0]], np.float32), np.array([[1.0]], np.float64)):
            assert np.asarray(m.predict(arr), float).ravel()[0] == want, const


def _session_mixed_model():
    """Inputs s (STRING) and x (FLOAT64), one per column; the probability
    output is [code(s), x], code mapping "a" -> 1, "b" -> 2 (null -> NaN)."""
    from omle.ir.enums import DataType, OutputRole
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.tensor import Tensor as IRTensor
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    import omle

    codes = Node(domain="omle.feature", op="MapValues",
                 inputs=[NodeInput(name=NameRef("s"))], outputs=[NodeOutput(name="code")],
                 attributes=[
                     omle.Attribute(name="keys", tensor=IRTensor(
                         type=TensorType(dtype=DataType.STRING, shape=[2]), string_data=["a", "b"])),
                     omle.Attribute(name="values", tensor=IRTensor(
                         type=TensorType(dtype=DataType.FLOAT64, shape=[2]), float64_data=[1.0, 2.0])),
                 ])
    both = Node(domain="omle.core", op="Concat",
                inputs=[NodeInput(name=NameRef("code")), NodeInput(name=NameRef("x"))],
                outputs=[NodeOutput(name="target_prob")])
    model = OMLEModel(
        inputs=[InputSpec(name="s", type=TensorType(dtype=DataType.STRING, shape=[-1])),
                InputSpec(name="x", type=TensorType(dtype=DataType.FLOAT64, shape=[-1]))],
        outputs=[OutputSpec(name="target_prob", role=OutputRole.PROBABILITY,
                            type=TensorType(dtype=DataType.FLOAT64, shape=[-1, 2]))],
        nodes=[codes, both])
    return omr.load_bytes(ir_to_bytes(model))


@pytest.mark.parametrize("string_dtype", ["object", "str"])
def test_session_dataframe_columns_match_model(string_dtype):
    """Session.predict_proba on a mixed DataFrame scores every row as
    Model.predict_proba does. Its registered-column fast path registered
    string columns under the float64 code, so their pointers were read as
    doubles; with pandas 3's Arrow strings it also read each string column's
    first value for every row; and a value null in one call stayed null in
    the next of the same size. It also looked for an output named "y_prob"."""
    pd = pytest.importorskip("pandas")
    m = _session_mixed_model()
    s = m.create_session()
    assert s._col_fast_path and s._use_registered
    df = pd.DataFrame({"s": pd.Series(["b", "a", "b", "a"], dtype=string_dtype),
                       "x": np.array([0.1, 0.2, 0.3, 0.4])})
    want = np.array([[2.0, 0.1], [1.0, 0.2], [2.0, 0.3], [1.0, 0.4]])
    np.testing.assert_allclose(np.asarray(m.predict_proba(df)), want)
    np.testing.assert_allclose(s.predict_proba(df), want, rtol=1e-6)
    with_null = df.astype({"s": object})
    with_null.loc[1, "s"] = None
    assert np.isnan(s.predict_proba(with_null)[1, 0])
    np.testing.assert_allclose(s.predict_proba(df), want, rtol=1e-6)  # same size again


def _label_model(in_dtype, out_dtype):
    """One input x ([N]); prediction = MapValues(x) at out_dtype, PREDICTION role."""
    from omle.ir.enums import DataType as D, OutputRole
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.tensor import Tensor as IRTensor
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    import omle

    vals = {"INT64": dict(int64_data=[7, 1 << 40]), "FLOAT64": dict(float64_data=[0.1, 1 + 1e-12]),
            "FLOAT32": dict(float32_data=[0.25, 0.5])}[out_dtype]
    node = Node(domain="omle.feature", op="MapValues",
                inputs=[NodeInput(name=NameRef("x"))], outputs=[NodeOutput(name="label")],
                attributes=[
                    omle.Attribute(name="keys", tensor=IRTensor(
                        type=TensorType(dtype=D.FLOAT64, shape=[2]), float64_data=[0.0, 1.0])),
                    omle.Attribute(name="values", tensor=IRTensor(
                        type=TensorType(dtype=getattr(D, out_dtype), shape=[2]), **vals)),
                    *([omle.Attribute(name="output_dtype", s=out_dtype)] if out_dtype != "FLOAT64" else []),
                ])
    model = OMLEModel(
        inputs=[InputSpec(name="x", type=TensorType(dtype=getattr(D, in_dtype), shape=[-1, 1]))],
        outputs=[OutputSpec(name="label", role=OutputRole.PREDICTION,
                            type=TensorType(dtype=getattr(D, out_dtype), shape=[-1]))],
        nodes=[node])
    return omr.load_bytes(ir_to_bytes(model))


@pytest.mark.parametrize("in_dtype,out_dtype", [("FLOAT32", "INT64"), ("FLOAT64", "FLOAT64"),
                                                ("FLOAT32", "FLOAT32")])
def test_session_predict_matches_model(in_dtype, out_dtype):
    """Session.predict returns what Model.predict does, at the output's dtype.
    Its fast path bound a float32 input and wrote a float32 output for every
    one-input model: an INT64 output (a classifier's labels) came back as
    garbage, a FLOAT64 one rounded. It also returned its reused buffer, so a
    second call of the same size overwrote the first call's result."""
    m = _label_model(in_dtype, out_dtype)
    s = m.create_session()
    x0 = np.array([[0.0], [1.0], [0.0]])
    x1 = np.array([[1.0], [1.0], [1.0]])
    want0, want1 = m.predict(x0), m.predict(x1)
    got0 = s.predict(x0)
    got1 = s.predict(x1)
    assert got0.dtype == want0.dtype and got0.shape == want0.shape == (3,)
    np.testing.assert_array_equal(got0, want0)
    np.testing.assert_array_equal(got1, want1)
    if out_dtype == "INT64":
        assert got0.tolist() == [7, 1 << 40, 7]
    if out_dtype == "FLOAT64":
        assert got1[0] == 1 + 1e-12
    assert s._fast_path  # every numeric prediction output takes it, at its own dtype
