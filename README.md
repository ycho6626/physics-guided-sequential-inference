# Physics-Guided Sequential Inference

[![Python tests](https://github.com/ycho6626/physics-guided-sequential-inference/actions/workflows/python-tests.yml/badge.svg)](https://github.com/ycho6626/physics-guided-sequential-inference/actions/workflows/python-tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Can hazardous materials be detected from noisy optical spectra?** A spectrum records light intensity
across wavelengths. This project simulates spectra of hazardous and benign materials, compares their
distributions, and follows the evidence through time. This repository is a public reconstruction of
research I conducted during my mandatory military service, using only synthetic optical spectra.

## What was built

A physics-based Monte Carlo simulator draws concentrations, mixtures and measurement conditions to
produce sequences of optical spectra. Eight indicators summarize the signal quality and shape of
each spectrum, and a generalized likelihood-ratio score measures how much adding two target
templates improves the fit. Wasserstein discriminant analysis projects these nine values to find
where hazardous and benign spectra differ most, entropic optimal transport scores the difference,
and a hidden Markov filter with fixed transition probabilities tracks its persistence over time.
Calibrated thresholds produce HOLD, RESCAN or CONFIRM recommendations.

![Optical inference: synthetic spectra → eight indicators and a spectral score → Wasserstein discriminant projection → transport score → fixed-transition hidden Markov filter → calibrated recommendations.](docs/figures/optical-inference.svg)

## What was found

On held-out data, every tested method reached an AUROC of only 0.52–0.56, so none separated hazardous
and benign materials well. AUROC is the probability that a randomly chosen hazardous sequence scores
above a randomly chosen benign one; 0.5 is chance and 1 is perfect.

The full method had no demonstrated AUROC advantage over versions without the transport score,
without the discriminant projection or without Markov switching, nor over simply summing the
likelihood-ratio score across frames.
In simulated episodes with a known onset, only one of 98 was confirmed within its time window, the
same one for every method that reports timing.

A separate simulation study recovered the strength ratio of two spectral bands of a material known
to be present. Detection in the same data failed when another material's spectrum had nearly the
same shape as the target's: none of the tested detectors reached 95% power, and only an oracle that
knew that material's contribution in each sample did. See the [case study](docs/CASE_STUDY.md).

The [results appendix](docs/OPERATIONAL_BENCHMARK.md) contains the tables, uncertainty and limits.

## Run it

Use Python 3.11 or 3.12 and a Unix-like shell:

```bash
./scripts/bootstrap.sh
./scripts/run_demo.sh
```

The default runs the full inference chain on a small built-in test set and writes scores, fitted
models, calibration and summaries to `runs/demo-primary/`.
It shows the method running but does not reproduce the published result.

```bash
./scripts/run_demo.sh --episode --out runs/demo-episode
./scripts/run_demo.sh --legacy --out runs/demo-legacy
./scripts/test_all.sh
```

Choose a fresh output directory for each run; existing results are never removed. The episode demo
adds known onset times and durations. The legacy demo retains the original alarm workflow; its report
commands remain available in the [code map](docs/ARCHITECTURE.md#original-alarm-and-reporting-workflow).
The test script runs the routine suite; the [appendix](docs/OPERATIONAL_BENCHMARK.md#reproduction-and-provenance)
also gives the full-suite commands and explains why the historical benchmark cannot be reproduced
from its public aggregate alone.

## Read the method

- [Technical note](TECHNICAL_OVERVIEW.md): intuition, equations and purpose for each stage, followed
  by the controls and validation work.
- [Results appendix](docs/OPERATIONAL_BENCHMARK.md): primary and episode tables, provenance and limits;
  [machine-readable results](docs/results/operational_benchmark.json).
- [Code map](docs/ARCHITECTURE.md): the main runner, original alarm/reporting workflow and separate
  case-study implementation.

[Repository scope](docs/SCOPE.md) · [Apache-2.0 license](LICENSE) · [Notice](NOTICE)
