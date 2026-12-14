#!/bin/bash
# NERSC Perlmutter, open-sample (HDF5) path: the event stage, then the PFParticle set flow with the event stage frozen,
# on the slim files of one stem. Same settings as scripts/train/train_all.sh.
# Submit from the repository root, with XSUM_ENV pointing at your conda env (sbatch passes it through):
#   export XSUM_ENV=/pscratch/sd/<initial>/<user>/xsum-env
#   sbatch -A <project>_g scripts/nersc/train_ub.sh
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH -t 01:00:00
#SBATCH -J xsum_ub
#SBATCH -o reports/slurm-%j.out
set -euo pipefail
module load conda
conda activate "${XSUM_ENV:?set XSUM_ENV to your conda env before sbatch}"
STEMS=${STEMS:-data/slim/BNB_All_NoWire_00}; OUT=${OUT:-reports}
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -u scripts/train/train_event.py "$OUT/event00" --stems $STEMS --epochs 30 --bs 512 --device cuda
python -u scripts/train/train_pfp.py "$OUT/pfp00" --init "$OUT/event00/model.pt" --stems $STEMS --epochs 120 --bs 512 --only-pfp --device cuda
echo "done: $OUT/event00 $OUT/pfp00"
