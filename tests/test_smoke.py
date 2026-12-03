"""Smoke tests: the package and core dependencies import."""

import importlib


def test_package_imports_and_has_version():
    import underwriting_pipeline

    assert underwriting_pipeline.__version__ == "0.1.0"


def test_core_dependencies_import():
    for module_name in ("pydantic", "structlog"):
        assert importlib.import_module(module_name) is not None
