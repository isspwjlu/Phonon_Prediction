"""Shared test fixtures."""

from pathlib import Path
import socket
import subprocess
import sys
import pytest

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES_DIR


@pytest.fixture
def run_cli():
    """Return a function that runs the m3gnet-phonon CLI as a subprocess."""
    def _run(*args, timeout=120):
        return subprocess.run(
            [sys.executable, "-m", "phonon_prediction", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    return _run


@pytest.fixture(scope="session")
def matgl_model_available() -> bool:
    """Return True if matgl can load M3GNet (requires network for first download)."""
    try:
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
