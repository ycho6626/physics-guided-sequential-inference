# Code Map and Retained Workflows

Start with the [technical note](../TECHNICAL_OVERVIEW.md); the [results appendix](OPERATIONAL_BENCHMARK.md)
contains the benchmark tables. This page locates the implementation and the work retained alongside it.

## Main distribution-comparison method

| Read in this order | Purpose |
|---|---|
| [Demo entry point](../scripts/run_demo.sh) | Run the primary or episode fixture without launching a full study. |
| [Main runner](../experiments/src/experiment_runner/operational_architecture.py) | Follow feature construction, WDA, transport scoring, filtering, calibration and evaluation in one file. |
| [Transport solver](../experiments/src/experiment_runner/operational_transport.py) | Inspect the numerical optimization and marginal residual calculation. |
| [Spectral detector](../experiments/src/experiment_runner/e1_target_detector.py) | Inspect the per-frame generalized likelihood-ratio feature. |
| [Primary configuration](../experiments/configs/operational_architecture_v1.json) · [episode configuration](../experiments/configs/operational_architecture_episode_v1.json) | Inspect the recorded populations, seeds, methods and comparison arms. |
| [Numerical tests](../experiments/tests/test_operational_numerics.py) · [architecture tests](../experiments/tests/test_operational_architecture.py) | Check the mathematical core and complete authored fixtures. |

The numerical functions, seed namespaces and frozen study configurations have not been moved or
renamed for presentation. Historical aggregate results remain in
[`docs/results/operational_benchmark.json`](results/operational_benchmark.json).

## Original alarm and reporting workflow

This path remains implemented and tested. Its distance-defined regimes and neural embedding are
different from the main method's WDA projection and transport score.

| Implementation | Role |
|---|---|
| [Simulator](../modules/01_simulator/README.md) | Synthetic hazardous and benign optical spectra. |
| [Indicators](../modules/02_indicators/README.md) | Eight spectral summaries. |
| [Regimes](../modules/03_regimes/README.md) | Hazard-referenced distance quantiles; transport diagnostic. |
| [Embedding](../modules/04_embeddings/README.md) | Supervised neural representation of regime labels and scores. |
| [Alarm stability](../modules/05_stability/README.md) | Four-state HMM and time to exit a confirmable state set. |
| [Policy](../modules/06_policies/README.md) | Persistence, hysteresis, cooldown and reason-coded recommendations. |
| [Reports](../modules/07_reports/README.md) | Template-based detection and review summaries for hazardous and benign materials. |

`./scripts/run_demo.sh --legacy` runs the corrected alarm experiment. The
[reporting README](../modules/07_reports/README.md) retains the standalone report command and its
required alarm-output inputs. Artifact names and configuration keys remain compatible.

The [experiment command reference](../experiments/README.md) retains baselines, ablations,
calibration, diagnostics, stress scenarios and reporting. New evaluation of the original workflow
uses [split-before-fit orchestration](../experiments/src/experiment_runner/corrected.py).
The earlier fit-before-split path requires `--allow-leaky-historical` and is for reproduction only.
The [validation history](VALIDATION.md) explains the difference.

The intermediate [representation/temporal comparison](../experiments/src/experiment_runner/representation_temporal.py)
also stays: it crosses raw indicators versus the original embedding with mixture versus HMM
readouts. It is not the WDA comparison.

## Separate calibrated case study

[Case-study results](CASE_STUDY.md) distinguish band-ratio recovery given presence from detection.

- [Recovery probe](../experiments/src/experiment_runner/redesign/calibrated_instrument_benchmark.py)
- [Detection probe](../experiments/src/experiment_runner/redesign/calibrated_detection_probe.py)
- [Calibration and null-control tests](../experiments/tests/test_calibrated_case_study.py)

The original planning references remain beside the implementation. Their algorithm, configuration
and interface details are still available through the linked component READMEs. All workflows
and their tests are retained.
