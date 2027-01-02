"""Format 0.8's expressions as text (omle docs/expression-syntax.md), and
omle.functions 0.3's case_when, between, nullif, greatest and least, run in
the runtime. The parser itself is tests/test_expression_text.cpp, on omle's
shared vectors."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import omle_runtime as omr

omle = pytest.importorskip("omle")
pd = pytest.importorskip("pandas")

NAN = math.nan


def _model(expr, dtype="FLOAT64", version="0.8.0"):
    m = omle.OMLEModel.from_dict({
        "metadata": {"name": "m", "format_version": version},
        "operator_imports": [{"namespace": "omle.core", "version": "0.5"}],
        "function_imports": [{"namespace": "omle.functions", "version": "0.3"}],
        "inputs": [{"name": n, "type": {"dtype": dtype, "shape": [-1]}} for n in ("x", "y")],
        "outputs": [{"name": "out"}],
        "nodes": [{"name": "d", "domain": "omle.core", "op": "Derive",
                   "inputs": [{"name": {"value": "x"}}, {"name": {"value": "y"}}],
                   "outputs": [{"name": "out"}],
                   "attributes": [{"name": "expr", "expr": expr}]}]})
    from omle.proto.convert import ir_to_bytes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return omr.load_bytes(ir_to_bytes(m))


def _run(expr, x, y, **kw):
    out = _model(expr, **kw).predict(pd.DataFrame({"x": x, "y": y}))
    return list(np.asarray(out, dtype=object).ravel())


def _same(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        if isinstance(w, float) and math.isnan(w):
            assert g is None or math.isnan(g), (got, want)
        else:
            assert g == pytest.approx(w, abs=1e-12) if isinstance(w, float) else g == w, \
                (got, want)


X = [0.95, 0.75, 0.2, NAN, 5.0]
Y = [1.0, 0.75, NAN, 2.0, 7.0]


@pytest.mark.parametrize("expr,want", [
    # a null condition is not true: the next pair, then the default
    ("case_when(x >= 0.9, 1.0, x >= 0.7, 2.0, 3.0)", [1.0, 2.0, 3.0, 3.0, 1.0]),
    ("between(x, 0.5, 1.0)", [1.0, 1.0, 0.0, NAN, 0.0]),
    # a null end: and's three-valued logic (false where the other end fails)
    ("between(x, y, 10.0)", [0.0, 1.0, NAN, NAN, 0.0]),
    ("nullif(x, y)", [0.95, NAN, 0.2, NAN, 5.0]),
    ("greatest(x, y, 0.5)", [1.0, 0.75, 0.5, 2.0, 7.0]),
    ("least(x, y)", [0.95, 0.75, 0.2, 2.0, 5.0]),
    ("ln1p(x) + -1.0 * y", [math.log1p(0.95) - 1.0, math.log1p(0.75) - 0.75, NAN, NAN,
                            math.log1p(5.0) - 7.0]),
])
def test_text_expressions_and_the_sql_conditionals(expr, want):
    _same(_run(expr, X, Y), want)


def test_strings():
    _same(_run("nullif(x, y)", ["a", "b", "c"], ["a", "x", "c"], dtype="STRING"),
          [NAN, "b", NAN])
    _same(_run("case_when(x = 'a', 'A', y = 'x', 'X', 'other')", ["a", "b", "c"],
               ["a", "x", "c"], dtype="STRING"), ["A", "X", "other"])


def test_a_0_7_model_is_refused():
    """0.8 is the oldest readable MINOR: a 0.7 model's expressions were trees."""
    with pytest.raises(Exception, match=r"0\.7\.0.*0\.8"):
        _model("x * 2.0 + y", version="0.7.0")


def test_text_that_does_not_parse_is_refused_with_its_position():
    with pytest.raises(Exception, match=r"1:7: expected '\)'.*rule 12\.12"):
        _model("ln1p(x")


def test_case_when_looks_only_at_what_it_selects():
    """A row error in a value case_when does not select is not one."""
    m = _model("case_when(x > 0.0, x, error_if(x < -1.0, 'too small', x))")
    out, errors = m.predict_rows(pd.DataFrame({"x": [2.0, -0.5, -3.0], "y": [0.0] * 3}))
    assert [e.row for e in errors] == [2]
    _same(list(np.asarray(out["out"]).ravel()), [2.0, -0.5, NAN])
