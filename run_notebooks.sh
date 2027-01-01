#!/bin/bash
# Execute the notebooks one after another: mobility matrices, dataset with the naive baselines,
# five architectures, comparison.
# Usage: bash run_notebooks.sh [virtual environment]
# The notebooks run in the directory of this script. With TRAIN = False (default in the notebooks),
# the saved weights are used and only the tables and figures are created again.
cd "$(dirname "$0")" || exit 1
if [ -n "$1" ]; then
    source "$1/bin/activate" || exit 1
fi

for nb in mobility_matrices_new.ipynb mobility_matrices.ipynb \
          mem_sim_final.ipynb \
          architectures_Baseline.ipynb architectures_ARMA.ipynb architectures_WaveNet.ipynb \
          architectures_STAEformer.ipynb architectures_modified_STAEformer.ipynb \
          architectures_comparison.ipynb
do
    echo "=== $(date '+%F %T') start $nb"
    if jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
    then
        echo "=== $(date '+%F %T') done $nb"
    else
        echo "=== $(date '+%F %T') FAILED $nb"
    fi
done
