#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
MODE=primary
OUT=""

usage() {
  echo "Usage: $0 [--episode | --legacy] [--out NEW_DIRECTORY]"
  echo "Default: operational primary smoke. --episode: episode smoke. --legacy: original alarm workflow."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --episode|--legacy)
      if [[ "$MODE" != primary ]]; then
        usage >&2
        exit 2
      fi
      MODE="${1#--}"
      shift
      ;;
    --out)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        usage >&2
        exit 2
      fi
      OUT="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing .venv. Run ./scripts/bootstrap.sh first." >&2
  exit 1
fi

cd "$ROOT"
OUT="${OUT:-runs/demo-$MODE}"
if [[ "$OUT" != /* ]]; then
  OUT="$ROOT/$OUT"
fi
if [[ -e "$OUT" ]]; then
  echo "Output already exists: $OUT. Choose a fresh --out directory; existing results are never removed." >&2
  exit 2
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$MODE" == legacy ]]; then
  "$PYTHON" experiments/scripts/run_corrected_experiment.py \
    --config experiments/configs/nominal.yaml \
    --plan "$ROOT/docs/VALIDATION.md" \
    --out "$OUT"
else
  CONFIG=experiments/configs/operational_architecture_v1.json
  if [[ "$MODE" == episode ]]; then
    CONFIG=experiments/configs/operational_architecture_episode_v1.json
  fi
  "$PYTHON" -m experiment_runner.operational_architecture \
    --config "$CONFIG" --out "$OUT" --smoke
fi

echo "Demo bundle: $OUT"
