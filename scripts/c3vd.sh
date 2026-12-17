#!/usr/bin/env bash
# Table III. Pass --initial for the first three rows.
set -euo pipefail
cd "$(dirname "$0")/.."
for prior in none depth dn; do
    echo "C3VD --prior $prior $*"
    python scripts/benchmark.py C3VD --prior "$prior" "$@"
done
