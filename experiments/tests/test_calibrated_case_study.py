"""Contract tests for the calibrated spectral-inference case study."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

from experiment_runner.redesign.calibrated_detection_probe import _TMPL, _nas
from experiment_runner.redesign.calibrated_feasibility_probe import _CAL_BUDGET_LAB
from experiment_runner.redesign.calibrated_instrument_benchmark import _derangement, cal_manifest


def test_calibration_manifest_is_target_independent() -> None:
    passed, manifest = cal_manifest(_CAL_BUDGET_LAB)

    assert passed
    assert manifest["uses_analyte_spectrum"] is False
    assert manifest["uses_interferent_spectrum"] is False
    assert manifest["uses_true_rho_or_labels"] is False


def test_wrong_family_control_has_no_fixed_points() -> None:
    order = _derangement(32, np.random.default_rng(7))

    assert sorted(order.tolist()) == list(range(32))
    assert np.all(order != np.arange(32))


def test_nas_removes_the_registered_template_direction() -> None:
    residual = _nas(_TMPL, _TMPL[None, :])

    assert np.linalg.norm(residual) < 1e-10


def test_published_recovery_ranges_average_seeds_across_all_settings() -> None:
    record_path = Path(__file__).resolve().parents[2] / "docs/results/calibrated_recovery_reproduction.json"
    record = json.loads(record_path.read_text())
    cells = record["records"] + record.get("diagnostic_records", [])
    groups = {}
    for cell in cells:
        setting = (cell["calibration"], cell["fixed_bias_sigma"], cell["families"])
        groups.setdefault(setting, []).append(cell)

    expected = set(product(("lab-primary", "field-stress"), (0, 2, -2), (150, 250, 400)))
    assert set(groups) == expected
    means = {}
    for setting, seed_cells in groups.items():
        assert len(seed_cells) == 3
        assert {cell["seed"] for cell in seed_cells} == {1, 2, 3}
        means[setting] = {metric: float(np.mean([cell[metric] for cell in seed_cells])) for metric in ("slope", "rmse")}
        if setting[2] >= 250:
            assert all(cell["all_checks_pass"] for cell in seed_cells)
            assert all(cell["wrong_family_null95"] < 0.15 for cell in seed_cells)
        else:
            assert all(cell["recovery_pass"] and cell["shortcut_pass"] for cell in seed_cells)
            assert any(not cell["control_powered"] for cell in seed_cells)

    for metric in ("slope", "rmse"):
        values = [setting[metric] for setting in means.values()]
        limits = [min(values), max(values)]
        assert np.round(limits, 3).tolist() == record["published_summary"][f"{metric}_range"]
        np.testing.assert_allclose(limits, record["seed_mean_summary"][f"{metric}_range"], rtol=0, atol=1e-15)
    assert record["published_summary"]["aggregation"] == "range_of_three_seed_means_over_18_settings"
    assert record["published_summary"]["verdict_min_families"] == 250
