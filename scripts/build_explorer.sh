#!/bin/bash
#SBATCH --job-name=vmfstream-explorer
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --nodelist=yilliqiya
#SBATCH --output=/mnt/cluster/projects/vmfstream/logs/slurm-%x-%j.out
#
# The documentation's explorer: 28 readings of the Portal, one per worker (scripts/build_explorer.py). The points must
# be projected first, outside Slurm, as the docs' examples are: build_explorer.py --points.
set -euo pipefail
cd /mnt/cluster/projects/vmfstream
echo "$(date -Is) $(hostname -s)"
.venv/bin/python scripts/build_explorer.py 12
echo "$(date -Is) done"
