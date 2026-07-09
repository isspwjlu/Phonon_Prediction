"""Shared test fixtures."""

from pathlib import Path
import socket
import pytest

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES_DIR


@pytest.fixture(scope="session")
def matgl_model_available() -> bool:
    """Return True if matgl can load M3GNet (requires network for first download)."""
    try:
        # Quick check: can we resolve huggingface.co?
        socket.create_connection(("huggingface.co", 443), timeout=3)
    except (socket.timeout, OSError):
        return False
    return True


def pytest_collection_modifyitems(config, items):
    """Skip slow tests that require matgl network access if unavailable."""
    try:
        socket.create_connection(("huggingface.co", 443), timeout=1)
        network_ok = True
    except (socket.timeout, OSError):
        network_ok = False

    skip_network = pytest.mark.skip(
        reason="huggingface.co unreachable; slow matgl tests require network for model download"
    )
    if not network_ok:
        for item in items:
            if "slow" in item.keywords or "model" in item.name.lower():
                item.add_marker(skip_network)
