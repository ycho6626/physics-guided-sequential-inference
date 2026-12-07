# Physics-Guided Sequential Inference

[![Python tests](https://github.com/ycho6626/physics-guided-sequential-inference/actions/workflows/python-tests.yml/badge.svg)](https://github.com/ycho6626/physics-guided-sequential-inference/actions/workflows/python-tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Can hazardous materials be detected from noisy optical spectra?** A spectrum records light intensity
across wavelengths. This project simulates spectra of hazardous and benign materials, compares their
distributions, and follows the evidence through time.

## What was built

A physics-based Monte Carlo simulator draws concentrations, mixtures and measurement conditions to
produce sequences of optical spectra. Wasserstein discriminant analysis learns a projection to
emphasize differences between hazardous and benign training distributions. Entropic optimal transport matches those
distributions to construct a score for each new spectrum. A hidden Markov filter tracks target
presence with fixed transition probabilities, then calibrated thresholds produce HOLD, RESCAN or
CONFIRM recommendations.

![Optical inference: synthetic spectra → eight indicators and a spectral score → Wasserstein discriminant projection → transport score → fixed-transition hidden Markov filter → calibrated recommendations.](docs/figures/optical-inference.svg)

The filter also predicts the **expected number of future active frames, including re-entry**.
This is not an estimate of uninterrupted hazard duration.

## What was found

On the shared test sets of the primary and episode benchmarks, **every arm reached an AUROC of only
0.52–0.56, rounded to two decimal places: no method separated hazardous and benign materials well.**
AUROC measures ranking discrimination; 0.5 is chance ranking and 1 is perfect ranking.

The full method had no demonstrated AUROC advantage over versions without the transport score,
without the discriminant projection or without Markov switching, nor over a simple sum of per-frame
generalized likelihood-ratio scores, which compare spectral fits with and without target templates.
The version **without the transport score retains Wasserstein
discriminant analysis**. All timing-capable methods detected the same one of 98 eligible episodes.

A separate simulation study recovered the strength ratio of two spectral bands of a material known
to be present. Averaged over three seeds, the slope ranged from 0.974 to 0.985 and the
root-mean-square error from 0.126 to 0.178 across all 18 settings: two calibration grades, three
fixed biases and 150, 250 or 400 families. Each seed passed the recovery and shortcut checks;
the verdict counts only settings with at least 250 families, where the wrong-family control has
enough power. Its tested detectors without
privileged knowledge did not reach 95% detection power. An interferent is another material with an
overlapping spectral contribution. An oracle given the true per-sample
interferent reached 95% power at dose 0.30; this does not show what a detector without that knowledge
could achieve.

The [results appendix](docs/OPERATIONAL_BENCHMARK.md) contains the tables, uncertainty and limits.
The [case study](docs/CASE_STUDY.md) explains the separate parameter-recovery experiment.

## Run it

Use Python 3.11 or 3.12 and a Unix-like shell:

```bash
./scripts/bootstrap.sh
./scripts/run_demo.sh
```

The default runs the full inference chain on a small authored fixture and writes scores, fitted
models, calibration and summaries to `runs/demo-primary/`.
It checks execution, not the published benchmark result.

```bash
./scripts/run_demo.sh --episode --out runs/demo-episode
./scripts/run_demo.sh --legacy --out runs/demo-legacy
./scripts/test_all.sh
```

Choose a fresh output directory for each run; existing results are never removed. The episode demo
adds onset and duration truth. The legacy demo retains the original alarm workflow; its report
commands remain available in the [code map](docs/ARCHITECTURE.md#original-alarm-and-reporting-workflow).
The test script runs the routine suite; the [appendix](docs/OPERATIONAL_BENCHMARK.md#reproduction-and-provenance)
also gives the full-suite commands and explains why the historical benchmark cannot be reproduced
from its public aggregate alone.

## Read the method

- [Technical note](TECHNICAL_OVERVIEW.md): intuition, equations and purpose for each stage, followed
  by the controls and validation work.
- [Results appendix](docs/OPERATIONAL_BENCHMARK.md): primary and episode tables, provenance and limits;
  [unchanged machine-readable results](docs/results/operational_benchmark.json).
- [Code map](docs/ARCHITECTURE.md): the main runner, original alarm/reporting workflow and separate
  case-study implementation.

This repository is a public reconstruction of research I conducted during my mandatory military service, using only synthetic optical spectra.

[Repository scope](docs/SCOPE.md) · [Apache-2.0 license](LICENSE) · [Notice](NOTICE)
