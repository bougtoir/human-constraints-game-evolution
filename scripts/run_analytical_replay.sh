#!/usr/bin/env bash
# Deterministic analytical replay from verified cached playout outputs and pinned upstream sources.
# Does NOT run fresh Java Ludii playouts (which use non-deterministic ThreadLocalRandom in UCT).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [ ! -d "data/raw/ludii_v1.3.14/Common/res/lud" ] || [ ! -d "data/raw/collins_intuitive_game_reasoning" ]; then
  echo "ERROR: Upstream raw sources missing under data/raw/. Run bash scripts/acquire_upstream_sources.sh first." >&2
  exit 1
fi

python3 scripts/08_gate1_5_family_heterogeneity.py
python3 scripts/10_gate1_5_policy_and_censoring.py --reuse-verified-cache
python3 scripts/11_gate1_5_human_validation_closure.py
python3 scripts/14_gate2_rule_function_closure.py
python3 scripts/12_build_canonical_summary.py
python3 scripts/build_figures.py
python3 scripts/export_tables_and_numbers.py
python3 -m unittest discover -s tests -v
echo "Deterministic analytical replay completed successfully."
