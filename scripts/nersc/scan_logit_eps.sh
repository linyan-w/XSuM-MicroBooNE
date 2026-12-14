#!/bin/bash
# NERSC Perlmutter: the event stage alone at one setting of the logit transforms, evaluated on the validation split
# (choose on val, quote on test). One job per setting; EPS (logit clip), FW (flash window: fixed | fit) and SEED pick it.
# Submit from the repository root:
#   export XSUM_ENV=/pscratch/sd/<initial>/<user>/xsum-env
#   for e in 1e-2 1e-3 1e-4 1e-6; do EPS=$e sbatch -A <project>_g scripts/nersc/scan_logit_eps.sh; done
#   for s in 0 1 2; do for w in fixed fit; do FW=$w SEED=$s sbatch -A <project>_g scripts/nersc/scan_logit_eps.sh; done; done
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
EPS=${EPS:-1e-3}; FW=${FW:-fixed}; SEED=${SEED:-0}
STEMS=${STEMS:-data/slim/BNB_All_NoWire_00}
OUT="reports/eps/${EPS}_${FW}_s${SEED}"
python -u scripts/train/train_event.py "$OUT" --stems $STEMS --epochs 30 --bs 512 --device cuda \
  --logit-eps "$EPS" --flash-window "$FW" --seed "$SEED" --eval-split val
echo "done: $OUT"
