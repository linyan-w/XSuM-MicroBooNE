#!/bin/bash
# NERSC Perlmutter, NTuple path: both stages and the nu_mu CC cut-flow (scripts/train/train_ntuple.py).
# Submit from the repository root, with XSUM_ENV pointing at your conda env (sbatch passes it through):
#   export XSUM_ENV=/pscratch/sd/<initial>/<user>/xsum-env
#   sbatch -A <project>_g scripts/nersc/train_ntuple.sh                                      # reports/nt, all events
#   N_EVENTS=200000 OUT=reports/nt_200k sbatch -A <project>_g scripts/nersc/train_ntuple.sh   # a subset (statistics curve)
#   SEED=1 OUT=reports/nt_s1 sbatch -A <project>_g scripts/nersc/train_ntuple.sh             # an ensemble member
#   HOLDOUT=10 OUT=reports/nt_hold_mec sbatch -A <project>_g scripts/nersc/train_ntuple.sh   # trained without MEC
#   EVAL_INT=10 OUT=reports/nt sbatch -A <project>_g scripts/nersc/train_ntuple.sh           # evaluate on MEC events only
#   Q_EVENT=all Q_PFP=all OUT=reports/nt_q sbatch -A <project>_g scripts/nersc/train_ntuple.sh  # quantile transforms everywhere
#   Q_PFP=trk_score,trk_llr_pid_score,shr_llr_pid_score FINETUNE=1 OUT=reports/nt_v4b sbatch ...  # PID scores by quantile, encoder unfrozen
#   NO_GEOMETRY=1 NO_TOK=1 OUT=reports/nt_flat sbatch -A <project>_g scripts/nersc/train_ntuple.sh  # the ablation: no walls, no ranges
# Finished stages are skipped, so if the wall clock runs out, resubmit the same line and it carries on from there;
# with both models present the job only evaluates.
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
EXTRA="--seed ${SEED:-0}"
[ -n "${N_EVENTS:-}" ] && EXTRA="$EXTRA --n-events $N_EVENTS"
[ -n "${HOLDOUT:-}" ] && EXTRA="$EXTRA --holdout-interaction $HOLDOUT"
[ -n "${EVAL_INT:-}" ] && EXTRA="$EXTRA --eval-interaction $EVAL_INT"
[ -n "${Q_EVENT:-}" ] && EXTRA="$EXTRA --quantile-event $Q_EVENT"
[ -n "${Q_PFP:-}" ] && EXTRA="$EXTRA --quantile-pfp $Q_PFP"
[ "${NO_GEOMETRY:-0}" = 1 ] && EXTRA="$EXTRA --no-geometry"
[ "${NO_TOK:-0}" = 1 ] && EXTRA="$EXTRA --no-tok-physics"
[ "${FINETUNE:-0}" = 1 ] && EXTRA="$EXTRA --finetune-encoder"
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -u scripts/train/train_ntuple.py "$OUT" --stems $STEMS --device cuda $EXTRA
echo "done: $OUT"
