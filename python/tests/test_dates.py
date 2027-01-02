"""DATE and TIMESTAMP inputs: pandas' and Python's date values convert to the
format's numbers (days, milliseconds), and the date functions read them."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

import omle_runtime as omr

omle = pytest.importorskip("omle")
pd = pytest.importorskip("pandas")


def _model() -> bytes:
    """Inputs d (DATE), t (TIMESTAMP), s (STRING); each output one Derive."""
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar
    from omle.proto.convert import ir_to_bytes

    def fn(name, *args):
        return Expression.from_apply(f"omle.functions.{name}", *args)

    def lit(v):
        return Expression.from_literal(Scalar.string(v) if isinstance(v, str) else Scalar.int(v))

    ref = Expression.from_ref
    exprs = {
        "year": (fn("year", ref("d")), "d"),
        "dow": (fn("day_of_week", ref("d")), "d"),
        "hour_ist": (fn("hour", ref("t"), lit("+05:30")), "t"),
        "day_of_t": (fn("to_date", ref("t")), "t"),
        "parsed": (fn("parse_date", ref("s"), lit("dd/MM/yyyy")), "s"),
        # a date a Derive computes, read by another Derive: its kind carries
        "next_month": (fn("add_months", ref("d"), lit(1)), "d"),
    }
    nodes = [omle.Node(name=f"n_{k}", domain="omle.core", op="Derive",
                       inputs=[omle.NodeInput(name=src)], outputs=[omle.NodeOutput(name=k)],
                       attributes=[omle.Attribute(name="expr", expr=e)])
             for k, (e, src) in exprs.items()]
    nodes.append(omle.Node(name="n_m", domain="omle.core", op="Derive",
                           inputs=[omle.NodeInput(name="next_month")],
                           outputs=[omle.NodeOutput(name="month_after")],
                           attributes=[omle.Attribute(name="expr",
                                                      expr=fn("month", ref("next_month")))]))

    def spec(name, dtype):
        return omle.InputSpec(name=name, type=omle.TensorType(dtype=dtype, shape=[-1]))

    return ir_to_bytes(omle.OMLEModel(
        metadata=omle.ModelMetadata(name="dates"),
        operator_imports=[omle.NamespaceImport(namespace="omle.core", version="0.2")],
        function_imports=[omle.NamespaceImport(namespace="omle.functions", version="0.3")],
        inputs=[spec("d", omle.DataType.DATE), spec("t", omle.DataType.TIMESTAMP),
                spec("s", omle.DataType.STRING)],
        outputs=[omle.OutputSpec(name=k) for k in [*exprs, "month_after"]],
        nodes=nodes))


def _run(frame):
    from omle_runtime import _ext, _prepare_col_data, _temporal_frame
    model = omr.Model.load_bytes(_model())
    names, data = _prepare_col_data(_temporal_frame(frame, model.inputs))
    keys = ["year", "dow", "hour_ist", "day_of_t", "parsed", "next_month", "month_after"]
    out = _ext.model_predict_columns(model._ptr, names, data, keys)
    return {k: np.asarray(out[k], float).ravel() for k in keys}


def test_pandas_and_python_date_values():
    frame = pd.DataFrame({
        "d": [dt.date(2024, 1, 31), dt.date(1969, 12, 31), None],
        "t": pd.to_datetime(["2024-02-29 23:30:15.250", "1969-12-31 23:59:59.9999", None]),
        "s": ["29/02/2024", "31/02/2024", None],
    })
    got = _run(frame)
    np.testing.assert_array_equal(got["year"], [2024, 1969, np.nan])
    np.testing.assert_array_equal(got["dow"], [3, 3, np.nan])          # Wednesdays
    np.testing.assert_array_equal(got["hour_ist"], [5, 5, np.nan])
    np.testing.assert_array_equal(got["day_of_t"], [19782, -1, np.nan])  # rounded down
    np.testing.assert_array_equal(got["parsed"], [19782, np.nan, np.nan])
    np.testing.assert_array_equal(got["next_month"], [19782, 30, np.nan])  # 02-29, 1970-01-31
    np.testing.assert_array_equal(got["month_after"], [2, 1, np.nan])


def test_a_time_zone_aware_timestamp_is_read_as_its_instant():
    frame = pd.DataFrame({
        "d": [dt.date(2024, 1, 1)],
        "t": pd.to_datetime(["2024-03-01 05:00:15.250+05:30"]),
        "s": ["01/01/2024"],
    })
    assert _run(frame)["day_of_t"][0] == 19782          # 2024-02-29 in UTC


def test_numbers_are_taken_as_days_and_milliseconds():
    frame = pd.DataFrame({"d": [19782.0], "t": [1709249415250.0], "s": ["x"]})
    got = _run(frame)
    assert got["year"][0] == 2024 and got["hour_ist"][0] == 5
