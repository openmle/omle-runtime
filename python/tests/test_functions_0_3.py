"""omle.functions 0.3's math and string functions on omle's shared cases
(tests/functions/cases.json, in the omle repository beside this one), which
omle.js runs too."""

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

_FILE = Path(omle.__file__).resolve().parents[2] / "tests" / "functions" / "cases.json"
if not _FILE.exists():
    pytest.skip("needs omle's tests/functions/cases.json (omle checked out alongside)",
                allow_module_level=True)
CASES = json.loads(_FILE.read_text())["cases"]


def _num(v):
    return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}.get(v, v) \
        if isinstance(v, str) else v


@pytest.mark.parametrize("case", CASES, ids=[c["expr"] for c in CASES])
def test_case(case):
    from omle.proto.convert import ir_to_bytes
    inputs = case["inputs"]
    dtype = {k: "STRING" if any(isinstance(v, str) for v in vs) else "FLOAT64"
             for k, vs in inputs.items()}
    m = omle.OMLEModel.from_dict({
        "metadata": {"name": "m", "format_version": omle.FORMAT_VERSION},
        "operator_imports": [{"namespace": "omle.core", "version": "0.5"}],
        "function_imports": [{"namespace": "omle.functions", "version": "0.3"}],
        "inputs": [{"name": k, "type": {"dtype": dtype[k], "shape": [-1]}} for k in inputs],
        "outputs": [{"name": "o"}],
        "nodes": [{"name": "d", "domain": "omle.core", "op": "Derive",
                   "inputs": [{"name": {"value": k}} for k in inputs], "outputs": [{"name": "o"}],
                   "attributes": [{"name": "expr", "expr": case["expr"]}]}]})
    assert omle.validate(m).is_valid, str(omle.validate(m))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = omr.load_bytes(ir_to_bytes(m))
    frame = pd.DataFrame({k: [_num(v) if dtype[k] == "FLOAT64" else v for v in vs]
                          for k, vs in inputs.items()})
    got = list(np.asarray(model.predict(frame), dtype=object).ravel())
    for k, (g, w) in enumerate(zip(got, case["want"])):
        w = _num(w)
        if w is None:
            assert g is None, (k, got)
        elif isinstance(w, str):
            assert g == w, (k, got)
        elif math.isnan(w):
            assert g is None or math.isnan(float(g)), (k, got)
        else:
            # A math function may differ in the last bits (README, Numeric Precision).
            assert math.isclose(float(g), w, rel_tol=1e-14, abs_tol=0.0) or float(g) == w, (k, got)
