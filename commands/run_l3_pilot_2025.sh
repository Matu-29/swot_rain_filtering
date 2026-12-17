#!/usr/bin/env bash
# Pilot run before the full 2025 L3 filtering: one file out of EVERY, spread over
# the whole year, written to scratch. Check the outputs afterwards with
# commands/check_filter_outputs.py.
#
# Usage:
#   bash commands/run_l3_pilot_2025.sh
#   EVERY=50 bash commands/run_l3_pilot_2025.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PYTHON="${PYTHON:-/home/ilarroch/conda-env/seastatesenv/bin/python}"
SWOT_ROOT="/scale/project/wave/WW3/PROJECT/SWOT/WindWave-L3"
IMERG_ROOT="/reference/remote-sensing/public/precipitation/precipitation-rate/global/nasa/multisensor/gpm_3imerghhl/v7b"
OUTPUT_DIR="${OUTPUT_DIR:-/scratch/ilarroch/SWOT_RAIN_FILTERED/L3_pilot_2025}"
EVERY="${EVERY:-20}"

# Only standard L3 files (the [0-9] excludes the "Extended" files)
PATTERN="cycle_*/SWOT_L3_LR_WIND_WAVE_[0-9]*.nc"

# No swh_karin_qual in L3 → --no-native-filtering (only the range check and the MAD filter clean Hs)
"$PYTHON" "$ROOT/commands/run_filter.py" \
  --l3 \
  --compress \
  --no-native-filtering \
  --swot-root "$SWOT_ROOT" \
  --pattern "$PATTERN" \
  --imerg-root "$IMERG_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --failure-log "$OUTPUT_DIR/filter_failures.log" \
  --skip-existing \
  --every "$EVERY" \
  --imerg-rain-threshold 0.1 \
  --scale-MAD 5.0 \
  --window-size 60 \
  --kernel-size-nan 1 \
  --step-to-crop-at-edges 0 \
  --untrustable-hs 40.0 \
  --start-date 2025-01-01 \
  --end-date 2025-12-31 \
  "$@"
