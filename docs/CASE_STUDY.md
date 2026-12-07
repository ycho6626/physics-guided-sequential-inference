# Case Study: Calibrated Multi-Frame Spectral Inference

## Question

Can a calibrated multi-frame observation recover a physically varying two-band parameter in the presence of a co-located interferent, and does the same observation support a reliable present/absent decision?

The two estimands are different:

- **Parameter recovery:** given that the analyte is present, recover its band-strength ratio across a family.
- **Detection:** decide whether the analyte is present while holding false positives below a fixed limit.

## Measurement Design

The generator includes two analyte bands, a target-independent co-located interferent, band-asymmetric illumination, baseline variation, and noise. Multiple frames provide a genuine third mode through independently varying analyte and interferent concentrations. Calibration is instrument-side and target-independent; it does not reveal the clean analyte, interferent spectrum, labels, or latent ratio.

## Conditional-Recovery Result

The realizable pipeline combines calibrated illumination, blind multi-frame factorization, and
truth-free cross-family component selection. On the genuinely trilinear stratum, averaged over
three seeds, the slope ranged over `0.974–0.985` and the RMSE over `0.126–0.178` across all 18 tested
settings: two calibration grades, three fixed calibration biases and 150, 250 or 400 families.

Every seed passed the slope, RMSE, invalid-ratio, merged-component and recovery-versus-wrong-family
checks in every setting. No recovered ratio was invalid. The verdict counts only settings with
250 or more families, where the wrong-family control has enough power; the 150-family settings
remain diagnostic because that control is underpowered.

The result remained stable across the tested Gaussian width-difference family through a spectral condition number of roughly 1,700. Its binding scope is concentration-mode independence: it degrades when analyte and interferent trajectories become too correlated.

### Recovery reproduction

The unchanged probe reproduces the published recovery ranges across all 18 settings. Two reruns
of the 12 settings with at least 250 families are identical in every saved array and metric.
The [reproduction record](results/calibrated_recovery_reproduction.json) holds all 54 seed-level
values, the 18 setting means, the array hashes and the environment.

## Detection Result

Detection used one global critical level derived from analyte-absent data at `alpha = 0.05`, then asked for the smallest dose reaching 95% power (`C95`).

- An oracle given the true per-sample interferent reached 95% power at dose `0.30`. This does not show what a detector without that knowledge could achieve.
- The tested realizable detectors—single-spectrum matched response, blank-trained net-analyte-signal projection, and per-sample factorization—did not reach 95% power under near-collinear interference.

This is a feasibility-level negative over the tested detector class, not a proof that every detector must fail.

The unchanged detection probe was also rerun on December 7, 2026 and reproduced the oracle's
`C95 = 0.30`; none of the three tested detectors without privileged knowledge reached 95% power
at the tested doses.

## Scientific Conclusion

The calibrated observation supports **scoped conditional parameter recovery** but not a complete recovery-plus-detection claim. Multi-frame trilinearity can recover a ratio given presence even when per-sample specificity remains net-analyte-signal limited. Reporting the split avoids converting successful parameter recovery into unsupported detection performance.

## Reproduce

The selected case-study implementations are self-contained research probes:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=experiments/src .venv/bin/python -m experiment_runner.redesign.calibrated_instrument_benchmark
PYTHONPATH=experiments/src .venv/bin/python -m experiment_runner.redesign.calibrated_detection_probe
```

For individual seed values, `g_ratio_and_shortcut((seed,), F, sigma_random, fixed_d)` evaluates the
same recovery and control functions; `_fixed_grid` supplies the frozen calibration settings.
The console command also runs the original 150-family diagnostics and robustness probes.

These probes use a separate generator from the [main detection method](../TECHNICAL_OVERVIEW.md).
Their numerical implementations are retained unchanged. Historical comments and console labels in
the detection probe call the oracle a ceiling; the supported interpretation is the privileged
reference result stated above, not a bound on detectors without that knowledge.
