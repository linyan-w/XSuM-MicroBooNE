#!/bin/bash
# NERSC Perlmutter: scripts/evaluate/diagnostics.py on several trained NTuple models, one after another, each on the
# same test events and seeds, into reports/diag/<run>/ (diagnostics.json, figures, and the printed summary in log.txt).
#   export XSUM_ENV=/pscratch/sd/<initial>/<user>/xsum-env
#   sbatch -A <project>_g scripts/nersc/diagnostics.sh                              # nt_v3 nt_v4a nt_v4
#   RUNS="nt_v4a" N=50000 sbatch -A <project>_g scripts/nersc/diagnostics.sh        # one run, first 50k test events
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH -t 03:00:00
#SBATCH -J xsum_diag
#SBATCH -o reports/slurm-diag-%j.out
set -euo pipefail
module load conda
conda activate "${XSUM_ENV:?set XSUM_ENV to your conda env before sbatch}"
STEMS=${STEMS:-data/ntuple/run1}; RUNS=${RUNS:-"nt_v3 nt_v4a nt_v4"}
EXTRA=""; [ -n "${N:-}" ] && EXTRA="--n $N"
for r in $RUNS; do
  mkdir -p reports/diag/$r
  python -u scripts/evaluate/diagnostics.py reports/$r/pfp/model.pt --stems $STEMS --split test --out reports/diag/$r $EXTRA 2>&1 \
    | grep -v -i "nested_tensor\|warnings.warn" | tee reports/diag/$r/log.txt
done
echo "done: $RUNS"
