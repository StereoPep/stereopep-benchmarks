"""
Smoke tests for StereoPep benchmarks.

Each test launches a benchmark script with --epochs 1 --seed 0 and verifies:
  1. The script exits with code 0
  2. The output JSON file is created
  3. The JSON contains the expected metrics keys with numeric values

Requirements: internet access (to download stereopep-ano/StereoPep from HuggingFace)

Run all standard benchmarks:
    pytest test_benchmarks.py -v

Run a single benchmark:
    pytest test_benchmarks.py -v -k deeplc

Include ESM3 benchmarks (requires downloading large model weights):
    pytest test_benchmarks.py -v -m slow
    pytest test_benchmarks.py -v  # --slow-too flag not set by default
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARKS_DIR = Path(__file__).parent / "benchmarks"
OUTPUT_DIR = BENCHMARKS_DIR / "output"
TEST_SEED = 0
TEST_EPOCHS = 1

# Use the project venv Python so benchmark dependencies (datasets, torch, etc.) are available.
_VENV_PYTHON = Path(__file__).parent / ".DeepRT" / "bin" / "python"
PYTHON = str(_VENV_PYTHON) if _VENV_PYTHON.exists() else sys.executable

# (display_name, script_filename, output_stem)
STANDARD_BENCHMARKS = [
    ("deeplc",              "deeplc.py",             "results_deeplc"),
    ("deeprt_capsnet",      "deeprt_capsnet.py",      "results_deeprt_capsnet"),
    ("gin_scratch",         "gin_scratch.py",         "results_gin_scratch"),
    ("pretrained_gin",      "pretrained_gin.py",      "results_pretrained_gin"),
    ("transformer_scratch", "transformer_scratch.py", "results_transformer_scratch"),
    ("morgan_fp_mlp",       "morgan_fp_mlp.py",       "results_morgan_mlp"),
]

# ESM3 benchmarks require downloading large model weights (~300-600M params)
# (display_name, --model key, output_stem)
ESM3_BENCHMARKS = [
    ("esm3_sm",   "esm3_sm",   "results_esm3_sm_embedding"),
    ("esmc_300m", "esmc_300m", "results_esmc_300m_embedding"),
    ("esmc_600m", "esmc_600m", "results_esmc_600m_embedding"),
]

_EXPECTED_TOP_KEYS = {"benchmark", "seed", "test_metrics", "train_metrics", "stereo_metrics"}
_EXPECTED_METRIC_KEYS = {"pearson", "spearman", "rmse", "r2"}


def _run(script: str, extra_args: list[str] | None = None, timeout: int = 3600) -> subprocess.CompletedProcess:
    cmd = [
        PYTHON,
        str(BENCHMARKS_DIR / script),
        "--seed", str(TEST_SEED),
        "--epochs", str(TEST_EPOCHS),
    ] + (extra_args or [])
    return subprocess.run(cmd, timeout=timeout)


def _check_output(stem: str) -> None:
    out = OUTPUT_DIR / f"{stem}_seed{TEST_SEED}.json"
    assert out.exists(), f"Output file not created: {out}"

    data = json.loads(out.read_text())
    missing = _EXPECTED_TOP_KEYS - data.keys()
    assert not missing, f"JSON missing top-level keys: {missing}"

    device = data.get("config", {}).get("device", "")
    assert device == "cuda", (
        f"Benchmark ran on '{device}' instead of 'cuda' — GPU was not used"
    )

    metrics = data["test_metrics"]
    for key in _EXPECTED_METRIC_KEYS:
        assert key in metrics, f"test_metrics missing '{key}'"
        assert isinstance(metrics[key], (int, float)), (
            f"test_metrics['{key}'] = {metrics[key]!r} is not numeric"
        )


def test_dataset_download():
    """Verify the StereoPep HuggingFace dataset is accessible."""
    result = subprocess.run(
        [
            PYTHON, "-c",
            "from datasets import load_dataset; "
            "ds = load_dataset('stereopep-ano/StereoPep', 'StereoPep'); "
            "assert len(ds['train']) > 0, 'train split is empty'; "
            "print(f'train={len(ds[\"train\"])} val={len(ds[\"val\"])} test={len(ds[\"test\"])}')",
        ],
        timeout=300,
    )
    assert result.returncode == 0, "Dataset download failed"


@pytest.mark.parametrize(
    "name,script,stem",
    STANDARD_BENCHMARKS,
    ids=[b[0] for b in STANDARD_BENCHMARKS],
)
def test_benchmark_smoke(name: str, script: str, stem: str) -> None:
    result = _run(script)
    assert result.returncode == 0, (
        f"Benchmark '{name}' exited with code {result.returncode}"
    )
    _check_output(stem)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,model_key,stem",
    ESM3_BENCHMARKS,
    ids=[b[0] for b in ESM3_BENCHMARKS],
)
def test_esm3_benchmark_smoke(name: str, model_key: str, stem: str) -> None:
    result = _run("esm3_embedding.py", extra_args=["--model", model_key], timeout=7200)
    assert result.returncode == 0, (
        f"ESM3 benchmark '{name}' exited with code {result.returncode}"
    )
    _check_output(stem)
