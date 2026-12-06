#!/usr/bin/env bash
# Run the full stdlib-only test suite for the pointwise training delivery
# architecture. Usage:
#   ./run_tests.sh                 # discover all tests under tests/ (verbose)
#   ./run_tests.sh tests.test_01_core   # run specific unittest module(s)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ "$#" -gt 0 ]; then
    exec python3 -m unittest "$@"
fi
exec python3 -m unittest discover -s tests -v
