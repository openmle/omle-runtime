"""Row errors (the omle spec's README, Row Errors): an encoder's on_unknown /
on_missing "error" and error_if raise them; they pass to whatever reads the
row, but for the branch if does not take and the arguments coalesce does not
reach; predict raises the first, predict_rows reports each, its outputs null."""

from __future__ import annotations

import numpy as np
import pytest

import omle_runtime as omr

omle = pytest.importorskip("omle")
pd = pytest.importorskip("pandas")


def _fn(name, *args):
    from omle.ir.expression import Expression
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _lit(v):
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar
    if isinstance(v, str):
        return Expression.from_literal(Scalar.string(v))
    return Expression.from_literal(Scalar.float(float(v)))


def _derive(name, src, expr):
    return omle.Node(name=f"n_{name}", domain="omle.core", op="Derive",
                     inputs=[omle.NodeInput(name=s) for s in src],
                     outputs=[omle.NodeOutput(name=name)],
                     attributes=[omle.Attribute(name="expr", expr=expr)])


def _model(**policy) -> bytes:
    """s (STRING) -> code, an OrdinalEncoder over ["a", "b"] with the given
    policies -> code10 = code * 10; x (FLOAT64) -> the error_if outputs."""
    from omle.ir.expression import Expression
    from omle.proto.convert import ir_to_bytes
    ref = Expression.from_ref
    enc = omle.Node(
        name="enc", domain="omle.feature", op="OrdinalEncoder",
        inputs=[omle.NodeInput(name="s")], outputs=[omle.NodeOutput(name="code")],
        attributes=[
            omle.Attribute(name="categories", tensor=omle.Tensor(
                type=omle.TensorType(dtype=omle.DataType.STRING, shape=[2]),
                string_data=["a", "b"])),
            omle.Attribute(name="category_offsets", tensor=omle.Tensor(
                type=omle.TensorType(dtype=omle.DataType.INT64, shape=[2]), int64_data=[0, 2])),
            *[omle.Attribute(name=k, s=v) for k, v in policy.items()]])
    neg = _fn("less_than", ref("x"), _lit(0))
    nodes = [
        enc,
        _derive("code10", ["code"], _fn("mul", ref("code"), _lit(10))),
        _derive("checked", ["x"], _fn("error_if", neg, _lit("x is negative"), ref("x"))),
        # if looks only at the branch it takes: x < 0 takes 0.
        _derive("guarded", ["x"], _fn("if", neg, _lit(0),
                                      _fn("error_if", _fn("greater_than", ref("x"), _lit(100)),
                                          _lit("x is over 100"), ref("x")))),
        # coalesce stops at its first non-null argument: x itself, unless null.
        _derive("first", ["x"], _fn("coalesce", ref("x"),
                                    _fn("error_if", _lit(1), _lit("x is null"), _lit(0)))),
        _derive("sname", ["s"], _fn("error_if", _fn("equal", ref("s"), _lit("b")),
                                    _lit("s is b"), ref("s"))),
    ]

    def spec(name, dtype):
        return omle.InputSpec(name=name, type=omle.TensorType(dtype=dtype, shape=[-1]))

    return ir_to_bytes(omle.OMLEModel(
        metadata=omle.ModelMetadata(name="row_errors"),
        operator_imports=[omle.NamespaceImport(namespace="omle.feature", version="0.5"),
                          omle.NamespaceImport(namespace="omle.core", version="0.2")],
        function_imports=[omle.NamespaceImport(namespace="omle.functions", version="0.3")],
        inputs=[spec("s", omle.DataType.STRING), spec("x", omle.DataType.FLOAT64)],
        outputs=[omle.OutputSpec(name=n) for n in
                 ["code", "code10", "checked", "guarded", "first", "sname"]],
        nodes=nodes))


FRAME = pd.DataFrame({"s": ["a", "zzz", None, "b"], "x": [1.0, -2.0, 150.0, np.nan]})


def test_the_encoder_raises_on_an_unknown_category():
    from omle_runtime import _ext, _prepare_col_data
    model = omr.Model.load_bytes(_model(on_unknown="error"))
    with pytest.raises(omr.RowError, match=r"row 1: node 'enc': the value 'zzz' is not a known"):
        _ext.model_predict_columns(model._ptr, *_prepare_col_data(FRAME), ["code"])


def test_a_row_error_is_a_runtime_error():
    assert issubclass(omr.RowError, RuntimeError)


def test_predict_rows_nulls_the_rows_in_error_and_reports_them():
    model = omr.Model.load_bytes(_model(on_unknown="error", on_missing="error"))
    out, errors = model.predict_rows(FRAME)
    np.testing.assert_array_equal(out["code"].ravel(), [0, np.nan, np.nan, 1])
    # code10 reads code: the same rows are in error, raised by enc
    np.testing.assert_array_equal(out["code10"].ravel(), [0, np.nan, np.nan, 10])
    by = {(e.row, e.output): e for e in errors}
    assert by[(1, "code")].node == "enc" and "'zzz'" in by[(1, "code")].reason
    assert "missing" in by[(2, "code")].reason
    assert by[(1, "code10")].node == "enc"
    # error_if, if and coalesce
    np.testing.assert_array_equal(out["checked"].ravel(), [1, np.nan, 150, np.nan])
    assert by[(1, "checked")].reason == "x is negative"
    assert (3, "checked") not in by                     # a null condition is no error
    np.testing.assert_array_equal(out["guarded"].ravel(), [1, 0, np.nan, np.nan])
    assert by[(2, "guarded")].reason == "x is over 100"
    assert (1, "guarded") not in by                     # the branch if does not take
    np.testing.assert_array_equal(out["first"].ravel(), [1, -2, 150, np.nan])
    assert [r for (r, o) in by if o == "first"] == [3]  # only where x is null
    # a string output in error is None
    assert list(out["sname"].ravel()) == ["a", "zzz", None, None]
    assert by[(3, "sname")].reason == "s is b"
    # in row order
    assert [e.row for e in errors] == sorted(e.row for e in errors)


def test_without_a_policy_nothing_is_raised():
    model = omr.Model.load_bytes(_model())
    out, errors = model.predict_rows(FRAME, outputs=["code", "code10"])
    assert errors == []
    np.testing.assert_array_equal(out["code"].ravel(), [0, np.nan, np.nan, 1])


def test_only_the_requested_outputs_count():
    model = omr.Model.load_bytes(_model(on_unknown="error"))
    from omle_runtime import _ext, _prepare_col_data
    frame = pd.DataFrame({"s": ["a", "zzz"], "x": [1.0, 2.0]})   # code is in error for row 1
    res = _ext.model_predict_columns(model._ptr, *_prepare_col_data(frame), ["first"])
    assert "first" in res                                # code's errors are not first's
    with pytest.raises(omr.RowError):
        _ext.model_predict_columns(model._ptr, *_prepare_col_data(frame), ["code10"])


def test_a_parallel_call_reports_the_lowest_row():
    model = omr.Model.load_bytes(_model(on_unknown="error"), n_threads=4, min_parallel_rows=2)
    n = 64
    frame = pd.DataFrame({"s": ["a"] * n, "x": [1.0] * n})
    frame.loc[[9, 41, 50], "s"] = "zzz"
    from omle_runtime import _ext, _prepare_col_data
    with pytest.raises(omr.RowError, match=r"row 9:"):
        _ext.model_predict_columns(model._ptr, *_prepare_col_data(frame), ["code"])
    _, errors = model.predict_rows(frame, outputs=["code"])
    assert [e.row for e in errors] == [9, 41, 50]
