#!/bin/bash
# Pixel counts removed by the IMERG bulldozer and the MAD fine-scale filter, from the
# rain-filtered SWOT L3 files of 2025 (no filtering re-run). One array task per month,
# writing outputs/mask_stats/mask_stats_2025_MM.nc and mask_stats_files_2025_MM.csv.
#
# Submit (from the repository root):
#   mkdir -p logs/mask_stats && sbatch commands/submit_mask_stats_2025.slurm
# Then merge and plot:
#   python commands/plot_filter_mask_stats.py
#
#SBATCH --job-name=mask_stats
#SBATCH --partition=cpu
#SBATCH --array=1-12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mask_stats/mask_stats_2025_%a_%A.out

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="/home/ilarroch/conda-env/seastatesenv/bin/python"
YEAR="${YEAR:-2025}"
MONTH="$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== mask stats ${YEAR}-${MONTH} on $(hostname) — $(date -u) ==="
"$PYTHON" "$ROOT/commands/analyze_filter_masks.py" \
  --month "${YEAR}-${MONTH}" \
  --untrustable-hs 40.0 \
  --grid-res 1 \
  --regional-res 0.25 \
  --n-workers "${SLURM_CPUS_PER_TASK}" \
  --out-dir "$ROOT/outputs/mask_stats"

echo "Finished $(date -u) — elapsed ${SECONDS}s"
