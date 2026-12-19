"""Schema versions at load: refusals and advisories as Python sees them.

Before 1.0 every MINOR may renumber fields, so a model declaring another one is
refused: decoded against this build's field numbers it can hold values in the
wrong fields, verification cases included. What remains an advisory (a version
that is not MAJOR.MINOR.PATCH) reaches Python as a warning.

The C++ tests pin that decision. These pin the plumbing that carries it into
Python, which matters because the alternative — a library writing to stderr —
cannot be filtered, captured, or escalated.
"""

from __future__ import annotations

import warnings

import pytest

import omle_runtime as omr

from conftest import make_model_bytes

# Versions relative to the one this build reads, so a format bump needs no edit
# here. Before 1.0 only this MINOR is read.
_MAJ, _MIN, _ = (int(x) for x in omr.FORMAT_VERSION.split("."))
CURRENT = omr.FORMAT_VERSION
OLDER = [f"{_MAJ}.{m}.0" for m in range(_MIN)]
NEWER = f"{_MAJ}.{_MIN + 1}.0"
pytestmark = pytest.mark.skipif(_MAJ != 0, reason="these pin the pre-1.0 rule")


def _stump_ir():
    """conftest's 2-feature stump, as IR so metadata can be re-stamped."""
    from omle.proto.convert import get_pb2, proto_to_ir

    msg = get_pb2().OMLEModel()
    msg.ParseFromString(make_model_bytes(2, [(0, 0.5, 2.0, -2.0)]))
    return proto_to_ir(msg)


def _with_version(version: str) -> bytes:
    """A working 2-feature model, re-stamped with *version* and no verification."""
    from omle.proto.convert import ir_to_bytes

    model = _stump_ir()
    model.metadata.format_version = version
    model.verification = None
    return ir_to_bytes(model)


def _load_capturing(data: bytes):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = omr.Model.load_bytes(data)
    return model, [str(c.message) for c in caught
                   if issubclass(c.category, RuntimeWarning)
                   and "omle-runtime" in str(c.message)]


@pytest.mark.parametrize("version", [CURRENT, f"{_MAJ}.{_MIN}.7"])
def test_supported_version_loads_without_warning(version):
    model, msgs = _load_capturing(_with_version(version))
    assert model.num_inputs == 1
    assert msgs == []


def test_absent_version_loads_without_warning():
    # Descriptive metadata; a model without it is not suspect.
    model, msgs = _load_capturing(_with_version(""))
    assert model.num_inputs == 1
    assert msgs == []


@pytest.mark.parametrize("version", [*OLDER, NEWER, f"{_MAJ + 1}.0.0", "99.9.9"])
def test_another_version_is_refused(version):
    with pytest.raises(Exception, match=version.replace(".", r"\.")):
        omr.Model.load_bytes(_with_version(version))


def test_the_advisory_is_a_warning_and_so_can_be_escalated():
    """Routed through the warnings module, so -W error works on it.

    This is the property that a write to stderr would not have: a deployment
    that wants a malformed version to be fatal can make it fatal without the
    library offering an option for it.
    """
    data = _with_version("abc")
    model, msgs = _load_capturing(data)
    assert model.num_inputs == 1 and len(msgs) == 1 and "abc" in msgs[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="abc"):
            omr.Model.load_bytes(data)


def test_verification_does_not_rescue_another_version():
    """Before 1.0 the cases were decoded against the wrong field numbers too."""
    import omle
    from omle.ir.verification import (
        ModelVerification,
        NumericTolerance,
        TensorRef,
        VerificationCase,
    )
    from omle.proto.convert import ir_to_bytes

    TensorEntry, Tensor = omle.TensorEntry, omle.Tensor
    TensorType, DataType = omle.TensorType, omle.DataType

    model = _stump_ir()
    model.metadata.format_version = NEWER

    # X = [[1.0, 0.0]] → feat0 = 1.0 ≥ 0.5 → right leaf, −2.0
    model.tensor_entries = list(model.tensor_entries or []) + [
        TensorEntry(id="v_X", dense=Tensor(
            name="X",
            type=TensorType(dtype=DataType.FLOAT32, shape=[1, 2]),
            float32_data=[1.0, 0.0])),
        TensorEntry(id="v_score", dense=Tensor(
            name="score",
            type=TensorType(dtype=DataType.FLOAT32, shape=[1]),
            float32_data=[-2.0])),
    ]
    model.verification = ModelVerification(
        cases=[VerificationCase(inputs=[TensorRef(id="v_X")],
                                expected_outputs=[TensorRef(id="v_score")])],
        tolerance=NumericTolerance(atol=omle.Scalar(float_value=1e-5),
                                   rtol=omle.Scalar(float_value=1e-5)),
    )

    with pytest.raises(Exception, match=NEWER.replace(".", r"\.")):
        omr.Model.load_bytes(ir_to_bytes(model))
