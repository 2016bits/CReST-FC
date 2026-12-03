#!/usr/bin/env bash
# Run HOVER experiment 1.1 using the shared extraction and fitting pipeline.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROBE_ONLY=1 exec bash "$ROOT/scripts/run_hover_relation_experiments.sh"
