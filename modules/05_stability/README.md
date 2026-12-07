# Module 05 — Stability

## Purpose
Module 05 performs deterministic HMM-based alarm stability modeling over time-ordered risk-regime observations. It outputs per-timestep state posteriors, confirmable-state probability, persistence estimates, and stability grades for downstream decision policy.

## Original persistence definition
The default hidden states are `trusted`, `ambiguous`, `degraded` and `high_risk`. A configured
confirmable set usually contains `trusted`, or `trusted` and `ambiguous`. Persistence is the
expected remaining time in that set before first exit, weighted by the current state posterior.
It does not count later re-entry. The [algorithm reference](prd/algorithms.md#5-persistence--dwell-time-estimation)
gives the calculation and the requirement that expected exit time be finite.

This original alarm quantity differs from the main method's
[expected future active-frame count](../../TECHNICAL_OVERVIEW.md#5-track-target-presence-with-fixed-transitions).

## Non-goals
- Unconstrained deep sequence models as the primary method.
- Online learning or real-time execution guarantees.
- Direct HOLD, RESCAN or CONFIRM recommendations; the policy implementation produces those.

## Input Contract
Required input:
- `regime_scores.parquet` with:
  - `sample_id`
  - `sequence_id`
  - `timestamp`
  - `regime_label`
  - `risk_score`

Optional inputs (required by config-dependent observation mode):
- `embeddings.parquet` (`sample_id`, `z`) for continuous/hybrid `field: z`
- `indicators.parquet` (`sample_id`, `x`) for continuous/hybrid `field: x`

Metadata handling:
- preserves `label` and `scenario_id` when present
- verifies shared metadata consistency across joined artifacts when fields overlap
- fails closed on duplicate `sample_id`, join mismatch, or inconsistent metadata

Deterministic row ordering is sequence-safe:
- stable-sort by `sequence_id`, `timestamp`, `sample_id`

## CLI
```bash
cd modules/05_stability
PYTHONPATH=src python -m semgen stability \
  --regimes runs/.../reg/regime_scores.parquet \
  --embeddings runs/.../emb/embeddings.parquet \
  --config configs/stability.yaml \
  --out runs/.../stab
```

Required flags:
- `--regimes`
- `--config`
- `--out` (output directory)

Optional flags:
- `--embeddings`
- `--indicators`

Observation mode compatibility is validated fail-closed:
- `observations.use: discrete` -> `--regimes` only is sufficient
- `observations.use: continuous|hybrid` + `field: z` -> `--embeddings` required
- `observations.use: continuous|hybrid` + `field: x` -> `--indicators` required

### Frozen apply
`stability-apply` runs inference with a previously fitted model — no refitting,
no split, no statistic estimation:

```bash
cd modules/05_stability
PYTHONPATH=src python -m semgen stability-apply \
  --regimes runs/.../reg/regime_scores.parquet \
  --embeddings runs/.../emb/embeddings.parquet \
  --model runs/.../stab/hmm_model \
  --config configs/stability.yaml \
  --out runs/.../stab_apply
```

Required flags: `--regimes`, `--model` (directory with `params.json` +
`state_defs.json`), `--config`, `--out`. Optional: `--embeddings`,
`--indicators` (same observation-mode pairing rules as fit).

Fail-closed apply guarantees:
- the config's states, observation mode, and continuous field must agree with
  the frozen model
- fit-time `persistence.dt_seconds` and `outputs.include_smoothing` are stored
  in `state_defs.json:inference_settings`; the live config must match both, and
  apply uses the serialized values
- continuous/hybrid inputs are normalized with the frozen mean/std stored in
  `params.json` (`continuous_normalization`); statistics are never refit on
  the applied set, and a missing/disabled block fails closed when the mode
  requires it
- inference is per-sequence: a sequence's outputs depend only on its own rows
  and the frozen model

## Output Artifacts
`--out <dir>` writes (fit, `stability`):
- `stability.parquet`
- `hmm_model/params.json`
- `hmm_model/state_defs.json`
- `hmm_model/training_meta.json`
- `config_snapshot.yaml` (root-level)
- `stability_manifest.json`

Example layout:
```text
<out>/
  stability.parquet
  config_snapshot.yaml
  stability_manifest.json
  hmm_model/
    params.json
    state_defs.json
    training_meta.json
```

`params.json` (`hmm_params.v1`) includes the additive
`continuous_normalization` block ({enabled, method, mean, std}; `{enabled:
false}` when no continuous channel was normalized) so the serialized model is
self-contained for frozen apply.

`state_defs.json` (`hmm_state_defs.v1`) includes the additive
`inference_settings` block with exactly `dt_seconds` and `include_smoothing`.
These are the result-bearing inference settings frozen for apply; unrelated
training and presentation-only settings remain live configuration.

`stability-apply` writes only:
- `stability.parquet` (same schema as fit)
- `stability_apply_manifest.json` (module-manifest conventions plus
  `model_path`/`model_hash` over `params.json` + `state_defs.json`)

Apply never writes `hmm_model/` artifacts.

The original [diagnostics specification](prd/diagnostics.md) also calls for transition-matrix
plots and dwell-time distributions; these are diagnostic requirements, not additional files
promised by the fit/apply commands above.

## Stability Outputs
`stability.parquet` contains:
- `sequence_id`
- `timestamp`
- `sample_id`
- `p_state`
- `state_mle`
- `stability_grade`
- `p_confirmable`
- `persistence_steps`
- `persistence_seconds`
- `schema_version`

Also emitted when available/enabled:
- `hazard_posterior`
- `transition_alert`
- `reason_codes` (if `outputs.include_reason_codes: true`)
- preserved metadata: `label`, `scenario_id`, `regime_label`, `risk_score`

## Determinism
Given identical input artifact bytes, config, and code revision:
- sequence sorting, train/validation split, fitting, and inference are deterministic
- manifests and artifact hashes are reproducible for deterministic fields

`stability_manifest.json` follows the standardized module-manifest schema (`module_manifest.v1`) and excludes self-hashing.

## Testing
Module 05 is CPU-only.
The default non-slow test suite includes real upstream Module 04 interoperability, so the verified test stack includes CPU `torch` with `numpy<2`.

```bash
cd modules/05_stability
PYTHONPATH=src pytest -q -m "not slow"
```

Run slow regression explicitly:
```bash
cd modules/05_stability
PYTHONPATH=src pytest -q -m slow
```

## Authoritative Specs
See:
- `modules/05_stability/prd/interfaces.md`
- `modules/05_stability/prd/algorithms.md`
- `modules/05_stability/prd/configs.md`
- `modules/05_stability/prd/diagnostics.md`
- `modules/05_stability/prd/acceptance_tests.md`
