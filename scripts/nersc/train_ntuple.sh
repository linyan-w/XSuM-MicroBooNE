#!/bin/bash
# NERSC Perlmutter, NTuple path: both stages and the nu_mu CC cut-flow (scripts/train/train_ntuple.py).
# Submit from the repository root, with XSUM_ENV pointing at your conda env (sbatch passes it through):
#   export XSUM_ENV=/pscratch/sd/<initial>/<user>/xsum-env
#   sbatch -A <project>_g scripts/nersc/train_ntuple.sh
#   STEMS="data/ntuple/run1" OUT=reports/nt sbatch -A <project>_g scripts/nersc/train_ntuple.sh   # the defaults, spelled out
#   N_EVENTS=200000 OUT=reports/nt_200k sbatch -A <project>_g scripts/nersc/train_ntuple.sh       # a subset (statistics curve)
# Finished stages are skipped, so if the wall clock runs out, resubmit the same line and it carries on from there.
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH -J xsum_nt
#SBATCH -o reports/slurm-nt-%j.out
set -euo pipefail
module load conda
conda activate "${XSUM_ENV:?set XSUM_ENV to your conda env before sbatch}"
STEMS=${STEMS:-data/ntuple/run1}; OUT=${OUT:-reports/nt}
EXTRA=""; [ -n "${N_EVENTS:-}" ] && EXTRA="--n-events $N_EVENTS"
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -u scripts/train/train_ntuple.py "$OUT" --stems $STEMS --device cuda $EXTRA
echo "done: $OUT"
