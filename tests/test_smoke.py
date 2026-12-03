"""Smoke tests: the package and core dependencies import."""

import importlib

import pytest

import underwriting_pipeline

CORE_DEPENDENCIES = ["pydantic", "structlog"]


# ---------- package ----------


def test_package_installed_reports_version_0_1_0():
    version = underwriting_pipeline.__version__

    assert version == "0.1.0"


@pytest.mark.parametrize("module_name", CORE_DEPENDENCIES, ids=CORE_DEPENDENCIES)
def test_core_dependency_installed_imports_module(module_name):
    module = importlib.import_module(module_name)

    assert module.__name__ == module_name
