#!/usr/bin/env bash
# Compare speculate() performance between main and optimize branches.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

RESULTS_DIR="$REPO/benchmarks/results"
mkdir -p "$RESULTS_DIR"

BASELINE_BRANCH="main"
OPT_BRANCH="optimize/speculate-single-pass-match"
ORIG_BRANCH="$(git rev-parse --abbrev-ref HEAD)"

COMMON_ARGS=(
  --mode high_match
  --truncate-to-depth
  --max-depth 64
  --num-sequences 256
  --seq-len 4096
  --vocab-size 32000
  --max-spec-tokens 64
  --max-spec-factor 1.0
  --warmup-iters 200
  --num-iters 3000
  --context-lengths 32 64 128 256 512 1024 2048
)

build_and_run() {
  local branch="$1"
  local label="$2"
  local output="$3"

  echo ""
  echo ">>> Checking out ${branch}"
  git checkout "$branch"
  git checkout -- csrc/suffix_decoding/suffix_tree.cc csrc/suffix_decoding/suffix_tree.h 2>/dev/null || true

  if [ "$branch" = "$OPT_BRANCH" ]; then
    echo ">>> Applying optimized suffix matching"
    python3 benchmarks/integrate_opt.py
  fi

  echo ">>> Rebuilding extension for ${branch}"
  pip install -e . -q

  echo ">>> Running benchmark (${label})"
  python benchmarks/benchmark_speculate_match.py \
    "${COMMON_ARGS[@]}" \
    --label "$label" \
    --output "$output"
}

cleanup() {
  git checkout "$ORIG_BRANCH" >/dev/null 2>&1 || true
}
trap cleanup EXIT

BASELINE_JSON="$RESULTS_DIR/main.json"
OPT_JSON="$RESULTS_DIR/optimize.json"

build_and_run "$BASELINE_BRANCH" "main (baseline)" "$BASELINE_JSON"
build_and_run "$OPT_BRANCH" "optimize" "$OPT_JSON"

echo ""
echo ">>> Final comparison"
python benchmarks/benchmark_speculate_match.py \
  --compare-only "$BASELINE_JSON" "$OPT_JSON"

echo ""
echo "Results saved under: $RESULTS_DIR"
