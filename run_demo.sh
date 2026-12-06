#!/usr/bin/env bash
# Run the end-to-end fault drill.
#
# Default: REAL CPU worker processes (multiprocessing + fork), the canonical
# fault script (lost receipt, w1 killed twice, coordinator restart, late report
# after shard switch), snapshot-gated GC and a full audit.
#
# Examples:
#   ./run_demo.sh                         # real processes, 5 rounds, /tmp/pointwise-delivery-drill
#   ./run_demo.sh --inprocess --rounds 3  # fast deterministic in-process backend
#   ./run_demo.sh --workdir /tmp/my-run --rounds 4
#   ./run_demo.sh audit /tmp/pointwise-delivery-drill
#   ./run_demo.sh gc-explain /tmp/pointwise-delivery-drill --window 1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ "$#" -eq 0 ]; then
    exec python3 -m pointwise demo
fi
exec python3 -m pointwise "$@"
