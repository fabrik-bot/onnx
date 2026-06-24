# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from unittest.mock import MagicMock


def _ensure_onnx_importable() -> None:
    """Pre-populate sys.modules so that onnx is importable without the C extension.

    This conftest runs before any test collection. If the onnx package cannot be
    imported (because the C extension is not compiled), we install a MagicMock for
    every sub-module that would otherwise fail. Tests that only exercise pure-Python
    private functions can then be collected and run normally.
    """
    try:
        import onnx  # noqa: F401

        return  # C extension and protobuf stubs are available; nothing to do
    except (ImportError, ModuleNotFoundError):
        pass

    # onnx itself is not importable.  Register a stub for all known sub-modules
    # so that `import onnx`, `from onnx.reference.op_run import OpRun`, etc., work.
    _register_stub("onnx")
    for name in [
        "onnx.onnx_cpp2py_export",
        "onnx.onnx_cpp2py_export.checker",
        "onnx.onnx_cpp2py_export.defs",
        "onnx.onnx_cpp2py_export.inliner",
        "onnx.onnx_cpp2py_export.parser",
        "onnx.onnx_cpp2py_export.printer",
        "onnx.onnx_cpp2py_export.shape_inference",
        "onnx.onnx_cpp2py_export.version_converter",
        "onnx.onnx_pb",
        "onnx.onnx_ml_pb2",
        "onnx.serialization",
        "onnx.external_data_helper",
        "onnx.checker",
        "onnx.defs",
        "onnx.helper",
        "onnx.numpy_helper",
        "onnx.reference",
        "onnx.reference.op_run",
        "onnx.reference.ops",
        "onnx.reference.ops._op_common_indices",
        "onnx.reference.ops._op_common_pool",
    ]:
        _register_stub(name)

    # Set ONNX_ML on the top-level stub
    onnx_stub = sys.modules["onnx"]
    onnx_stub.ONNX_ML = True
    # Ensure pytest doesn't mistake MagicMock attributes for plugin specs
    onnx_stub.pytest_plugins = []


def _register_stub(name: str) -> MagicMock:
    if name in sys.modules:
        return sys.modules[name]
    mock = MagicMock()
    mock.__name__ = name
    mock.__package__ = name
    mock.__path__ = [f"/workspace/repo/{name.replace('.', '/')}"]
    mock.pytest_plugins = []
    sys.modules[name] = mock
    return mock


_ensure_onnx_importable()
