# conftest.py — pytest configuration for the benchmark test suite
#
# Sets asyncio mode so pytest-asyncio tests don't need @pytest.mark.asyncio
# on every async test individually.
# This file is automatically discovered by pytest in the project root.

import pytest


def pytest_configure(config):
    """Register custom markers to avoid PytestUnknownMarkWarning."""
    config.addinivalue_line(
        "markers",
        "gpu: mark test as requiring a real GPU (deselect with -m 'not gpu')"
    )
    config.addinivalue_line(
        "markers",
        "integration: mark test as requiring a running vLLM server"
    )
