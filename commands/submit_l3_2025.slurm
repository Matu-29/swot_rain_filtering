#!/bin/bash
# Rain filtering of SWOT L3 WindWave for one year (default 2025): one Slurm array task per month.
#
# Submit (from the repository root):
#   mkdir -p logs/l3_2025 && sbatch commands/submit_l3_2025.slurm
# Only some months:
#   sbatch --array=3,4 commands/submit_l3_2025.slurm
# Another year (YEAR must be exported; set the log folder too):
#   mkdir -p logs/l3_2024 && sbatch --export=ALL,YEAR=2024 --output=logs/l3_2024/swot_l3_2024_%a_%A.out commands/submit_l3_2025.slurm
#
#SBATCH --job-name=swot_l3_rain
#SBATCH --partition=cpu
#SBATCH --array=1-12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/l3_2025/swot_l3_2025_%a_%A.out

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="/home/ilarroch/conda-env/seastatesenv/bin/python"
SWOT_ROOT="/scale/project/wave/WW3/PROJECT/SWOT/WindWave-L3"
IMERG_ROOT="/reference/remote-sensing/public/precipitation/precipitation-rate/global/nasa/multisensor/gpm_3imerghhl/v7b"
OUTPUT_BASE="/scale/project/wave/WW3/PROJECT/AMPHITRITE/SWOT_RAIN_FILTERED/L3"
PATTERN="cycle_*/SWOT_L3_LR_WIND_WAVE_[0-9]*.nc"

YEAR="${YEAR:-2025}"
MONTH="$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")"
OUTPUT_DIR="${OUTPUT_BASE}/${YEAR}/${MONTH}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== SWOT L3 rain filter ${YEAR}-${MONTH} on $(hostname) — $(date -u) ==="
echo "Output: ${OUTPUT_DIR}"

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
  --month "${YEAR}-${MONTH}" \
  --imerg-rain-threshold 0.1 \
  --scale-MAD 5.0 \
  --window-size 60 \
  --kernel-size-nan 1 \
  --step-to-crop-at-edges 0 \
  --untrustable-hs 40.0

echo "Finished $(date -u) — elapsed ${SECONDS}s"
