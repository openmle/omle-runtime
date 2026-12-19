"""A null string (None, NaN or pandas.NA) is missing, not the empty string."""

from __future__ import annotations

import numpy as np
import pytest

import omle_runtime as omr

omle = pytest.importorskip("omle")


def _model() -> bytes:
    """Input s (STRING): s_out is s itself; code is its OrdinalEncoder index
    over the categories ["a", null] -- a null category, as converters record a
    category learned from missing values -- with 9 for anything else."""
    from omle.proto.convert import ir_to_bytes

    def strings(vals):
        return omle.Tensor(type=omle.TensorType(dtype=omle.DataType.STRING, shape=[len(vals)]),
                           string_data=vals)

    def nums(vals, dt=omle.DataType.FLOAT64):
        t = omle.TensorType(dtype=dt, shape=[len(vals)])
        return (omle.Tensor(type=t, int64_data=vals) if dt == omle.DataType.INT64
                else omle.Tensor(type=t, float64_data=vals))

    enc = omle.Node(
        name="enc", domain="omle.feature", op="OrdinalEncoder",
        inputs=[omle.NodeInput(name="s")], outputs=[omle.NodeOutput(name="code")],
        attributes=[omle.Attribute(name="categories", tensor=strings(["a", None])),
                    omle.Attribute(name="category_offsets",
                                   tensor=nums([0, 2], omle.DataType.INT64)),
                    omle.Attribute(name="encoded_values", tensor=nums([0.0, 1.0])),
                    omle.Attribute(name="default_values", tensor=nums([9.0]))])
    ident = omle.Node(name="id", domain="omle.core", op="Identity",
                      inputs=[omle.NodeInput(name="s")], outputs=[omle.NodeOutput(name="s_out")])
    return ir_to_bytes(omle.OMLEModel(
        metadata=omle.ModelMetadata(name="nulls"),
        operator_imports=[omle.NamespaceImport(namespace="omle.feature", version="0.2"),
                          omle.NamespaceImport(namespace="omle.core", version="0.2")],
        inputs=[omle.InputSpec(name="s", type=omle.TensorType(dtype=omle.DataType.STRING,
                                                              shape=[-1]))],
        outputs=[omle.OutputSpec(name="s_out"), omle.OutputSpec(name="code")],
        nodes=[enc, ident]))


def test_none_nan_and_na_are_null_and_empty_is_a_value():
    pd = pytest.importorskip("pandas")
    model = omr.Model.load_bytes(_model())
    frame = pd.DataFrame({"s": pd.Series(["a", "", None, np.nan, pd.NA], dtype=object)})
    from omle_runtime import _ext
    res = _ext.model_predict_columns(model._ptr, ["s"], [frame["s"].to_numpy(dtype=object)],
                                     ["s_out", "code"])
    np.testing.assert_array_equal(np.asarray(res["code"]).ravel(), [0, 9, 1, 1, 1])
    assert list(np.asarray(res["s_out"]).ravel()) == ["a", "", None, None, None]
