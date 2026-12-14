#!/bin/bash
# NERSC Perlmutter: the event stage alone at one logit clip, evaluated on the validation split (choose on val, quote
# on test). One job per value; submit the whole scan from the repository root:
#   export XSUM_ENV=/pscratch/sd/<initial>/<user>/xsum-env
#   for e in 1e-2 1e-3 1e-4 1e-6; do EPS=$e sbatch -A <project>_g scripts/nersc/scan_logit_eps.sh; done
#   python scripts/evaluate/compare_logit_eps.py reports/eps/*
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH -t 00:30:00
#SBATCH -J xsum_eps
#SBATCH -o reports/slurm-eps-%j.out
set -euo pipefail
module load conda
conda activate "${XSUM_ENV:?set XSUM_ENV to your conda env before sbatch}"
: "${EPS:?set EPS, e.g. EPS=1e-3 sbatch ...}"
STEMS=${STEMS:-data/slim/BNB_All_NoWire_00}
python -u scripts/train/train_event.py "reports/eps/$EPS" --stems $STEMS --epochs 30 --bs 512 --device cuda \
  --logit-eps "$EPS" --eval-split val
echo "done: reports/eps/$EPS"
