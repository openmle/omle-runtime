"""User-defined functions (DefineFunction), run: omle's shared cases
(tests/define_function/cases.json, in the omle repository beside this one),
which omle.js runs too. A call is its body, each parameter the argument's
value: also in strings, in a branch case_when does not take, and for row
errors raised in a body."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import omle_runtime as omr

omle = pytest.importorskip("omle")
pd = pytest.importorskip("pandas")

_FILE = Path(omle.__file__).resolve().parents[2] / "tests" / "define_function" / "cases.json"
if not _FILE.exists():
    pytest.skip("needs omle's tests/define_function/cases.json (omle checked out alongside)",
                allow_module_level=True)
CASES = json.loads(_FILE.read_text())


def _value(v):
    return math.nan if v == "NaN" else v


def _load(case):
    from omle.proto.convert import ir_to_bytes
    dtype = case.get("dtype", "FLOAT64")
    m = omle.OMLEModel.from_dict({
        "metadata": {"name": "m", "format_version": omle.FORMAT_VERSION},
        "operator_imports": [{"namespace": "omle.core", "version": "0.5"}],
        "function_imports": [{"namespace": "omle.functions", "version": "0.3"}],
        "inputs": [{"name": n, "type": {"dtype": dtype, "shape": [-1]}} for n in ("x", "y")],
        "outputs": [{"name": "out"}],
        "functions": [{"name": f["name"],
                       "parameters": [{"name": p, "data_type": dtype} for p in f["parameters"]],
                       "result_data_type": dtype, "body": f["body"]} for f in case["functions"]],
        "nodes": [{"name": "d", "domain": "omle.core", "op": "Derive",
                   "inputs": [{"name": {"value": "x"}}, {"name": {"value": "y"}}],
                   "outputs": [{"name": "out"}],
                   "attributes": [{"name": "expr", "expr": case["expr"]}]}],
    })
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return omr.load_bytes(ir_to_bytes(m))


@pytest.mark.parametrize("case", CASES["valid"], ids=[c["name"] for c in CASES["valid"]])
def test_case(case):
    frame = pd.DataFrame({k: [_value(v) for v in vs] for k, vs in case["inputs"].items()})
    out, errors = _load(case).predict_rows(frame)
    got = list(np.asarray(out["out"], dtype=object).ravel())
    want = [_value(w) for w in case["want"]]
    for k, (g, w) in enumerate(zip(got, want)):
        if isinstance(w, float) and math.isnan(w):
            assert g is None or math.isnan(g), (k, got)
        elif isinstance(w, str):
            assert g == w, (k, got)
        else:
            assert float(g) == w, (k, got)        # exact: float32 results included
    assert [e.row for e in errors] == case.get("row_errors", [])


def test_a_model_function_calling_itself_is_refused():
    case = next(c for c in CASES["invalid"] if c["name"] == "a function calling itself")
    with pytest.raises(Exception, match="13.7"):
        _load(case)
