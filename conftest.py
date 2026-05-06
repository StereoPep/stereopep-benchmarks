import subprocess
import sys
from pathlib import Path

import pytest

_VENV_PYTHON = Path(__file__).parent / ".DeepRT" / "bin" / "python"
_PYTHON = str(_VENV_PYTHON) if _VENV_PYTHON.exists() else sys.executable


def _cuda_available() -> bool:
    result = subprocess.run(
        [_PYTHON, "-c", "import torch; print(torch.cuda.is_available())"],
        capture_output=True, text=True, timeout=30,
    )
    return result.returncode == 0 and result.stdout.strip() == "True"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: marks tests that download large model weights (ESM3/ESM-C families)",
    )


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False, help="Run slow ESM3 tests")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-slow"):
        skip_slow = pytest.mark.skip(reason="Pass --run-slow to include ESM3 benchmarks")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)


@pytest.fixture(scope="session", autouse=True)
def require_gpu():
    if not _cuda_available():
        pytest.fail(
            "No CUDA GPU detected. All benchmarks must run on GPU. "
            "Make sure a CUDA-capable GPU is available and torch is installed with CUDA support."
        )
