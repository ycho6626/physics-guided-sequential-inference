"""The public demo selects bounded studies without discarding previous output."""

import json
import os
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def demo(tmp_path, repo_root):
    script = tmp_path / "scripts/run_demo.sh"
    script.parent.mkdir()
    shutil.copyfile(repo_root / "scripts/run_demo.sh", script)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps({"
        "'args': sys.argv[1:], 'threads': [os.environ[name] for name in "
        "('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')]}))\n"
    )
    python.chmod(0o755)
    capture = tmp_path / "invocation.json"

    def invoke(*args):
        result = subprocess.run(
            ["bash", str(script), *args],
            cwd=tmp_path.parent,
            env={**os.environ, "CAPTURE": str(capture)},
            capture_output=True,
            text=True,
            check=False,
        )
        return result, json.loads(capture.read_text()) if capture.exists() else None

    return invoke


@pytest.mark.parametrize("mode", ["primary", "episode"])
def test_demo_uses_operational_smoke(demo, tmp_path, mode):
    flags = [] if mode == "primary" else ["--episode"]
    result, invocation = demo(*flags, "--out", "runs/example")
    assert result.returncode == 0
    suffix = "" if mode == "primary" else "_episode"
    assert invocation["args"] == [
        "-m", "experiment_runner.operational_architecture",
        "--config", f"experiments/configs/operational_architecture{suffix}_v1.json",
        "--out", str(tmp_path / "runs/example"), "--smoke",
    ]
    assert invocation["threads"] == ["1", "1", "1"]


def test_original_alarm_workflow_remains_available(demo, tmp_path):
    result, invocation = demo("--legacy")
    assert result.returncode == 0
    assert invocation["args"] == [
        "experiments/scripts/run_corrected_experiment.py",
        "--config", "experiments/configs/nominal.yaml",
        "--plan", str(tmp_path / "docs/VALIDATION.md"),
        "--out", str(tmp_path / "runs/demo-legacy"),
    ]
    assert invocation["threads"] == ["1", "1", "1"]


def test_existing_output_is_preserved(demo, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    evidence = output / "evidence.txt"
    evidence.write_text("retain this result")
    result, invocation = demo("--out", str(output))
    assert result.returncode == 2
    assert invocation is None
    assert evidence.read_text() == "retain this result"


@pytest.mark.parametrize("flags", [["--execute"], ["--episode", "--legacy"], ["--out"]])
def test_demo_rejects_ambiguous_or_population_execution(demo, flags):
    result, invocation = demo(*flags)
    assert result.returncode == 2
    assert invocation is None
