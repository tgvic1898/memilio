#!/bin/bash
# Train all models again and run all experiments one after another, 12 to 13 hours on the GPU.
#
#   bash run_overnight.sh /path/to/.venv                    check everything, then start in the background
#   bash run_overnight.sh /path/to/.venv check              only check the data, the packages and the GPU
#   bash run_overnight.sh /path/to/.venv arma comparison    run only these steps again
#
# Progress and result of every step:   grep "===" overnight.log
#
# A failed step does not stop the following ones. Before a complete run, the results and weights of the
# earlier runs are moved to results_old/<date>/. The dataset itself is not generated again.

STEPS=(
    mobility          # mobility_matrices.ipynb
    dataset           # mem_sim.ipynb: dataset and naive baselines

    # The five models: training, evaluation and the NPI tests 1-10 at the end of the notebooks
    gcn               #  30 min
    arma              #  60 min
    wavenet           #  10 min
    staeformer        #  10 min
    modified          #  30 min
    comparison        # tables and figures of all models

    # Experiments with the trained modified STAEformer, 30 min
    npi_response      # change of the growth rate after an NPI, model against simulation
    swaps             # NPI plans and mobility matrices of other test samples
    runtime           # 1, 10 and 100 scenarios at once, on the GPU and the CPU
    counterfactual    # 20 test samples simulated in MEmilio with and without the first NPI

    # The modified STAEformer trained with one change, 30 min each
    no_npi            # without the NPI parameters
    no_mobility       # without the mobility matrix
    no_mask           # without the causal mask
    daily             # contact level of every day instead of change days and reduction factors
    growth            # additional loss on the daily growth rate of E
    epochs600         # up to 600 instead of 300 epochs, 50 min

    # STAEformer, Graph WaveNet and modified STAEformer trained several times
    seeds             #  90 min: two more seeds
    sizes             #  60 min: 20, 40 and 80 instead of 160 training matrices
    folds             # 220 min: grouped five-fold cross-validation

    comparison        # again with the results of all further runs
)
LOG=overnight.log


run_step() {
    case "$1" in
        mobility)        notebook mobility_matrices.ipynb ;;
        dataset)         notebook mem_sim.ipynb ;;
        gcn)             notebook architectures_Baseline.ipynb train ;;
        arma)            notebook architectures_ARMA.ipynb train ;;
        wavenet)         notebook architectures_WaveNet.ipynb train ;;
        staeformer)      notebook architectures_STAEformer.ipynb train ;;
        modified)        notebook architectures_modified_STAEformer.ipynb train ;;
        comparison)      notebook architectures_comparison.ipynb ;;

        npi_response)    python -u review_experiments.py baseline ;;
        swaps | runtime) python -u review_experiments.py "$1" ;;
        counterfactual)  counterfactual ;;
        no_npi | no_mobility | no_mask | daily | growth)
                         remove_checkpoint "$1" && python -u review_experiments.py train "$1" ;;
        epochs600)       remove_checkpoint epochs600 && epochs600 ;;

        seeds | folds)   python -u run_extra_trainings.py "$1" ;;
        sizes)           python -u run_extra_trainings.py sizes && python -u review_experiments.py report ;;
    esac
}


# Execute a notebook and save it with its outputs. With "train", the model is trained (TRAIN = True).
# The saved notebook always contains TRAIN = False, as in the repository.
notebook() {
    python -u - "$@" <<'EOF'
import os
import re
import sys

import nbformat
from nbclient import NotebookClient

name, train = sys.argv[1], "train" in sys.argv[2:]
nb = nbformat.read(name, as_version=4)


def set_train(value):
    cell = next(cell for cell in nb.cells if cell.get("id") == "settings")
    cell.source, count = re.subn(r"^TRAIN = \w+", f"TRAIN = {value}", cell.source, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"{name}: expected one line 'TRAIN = ...' in the settings")


if train:
    set_train(True)
NotebookClient(nb, timeout=None, resources={"metadata": {"path": os.getcwd()}}).execute()
if train:
    set_train(False)
nbformat.write(nb, name)
EOF
}


# review_experiments.py does not overwrite the weights of an interrupted training
remove_checkpoint() {
    rm -f "architectures_trained_weights/best_review_$1_90days.pth"
}


# The modified STAEformer with up to 600 epochs, all other settings stay the same
epochs600() {
    python -u - <<'EOF'
import os

import review_experiments as rev

rev.configure = lambda env, name: env.update(MAX_EPOCHS=600)
rev.use_thesis_style()
os.makedirs(rev.OUT, exist_ok=True)
rev.evaluate(rev.notebook("epochs600", train=True), "epochs600")
rev.report()
EOF
}


# MEmilio simulations with and without the first NPI
counterfactual() {
    python -u - <<'EOF'
import runpy
import sys

import memilio.simulation as mio

mio.set_log_level(mio.LogLevel.Error)    # otherwise the solver writes several hundred MB into the log
sys.argv = ["review_experiments.py", "counterfactual"]
runpy.run_path("review_experiments.py", run_name="__main__")
EOF
}


# Check everything that could stop a run in the night
check() {
    python -W ignore - <<'EOF' || return 1
import importlib
import inspect
import json
import os
import re
import shutil
import sys

path = os.getcwd()
errors, notes = [], []

for package in ("torch", "torch_geometric", "nbclient", "ipykernel", "pandas", "scipy", "matplotlib",
                "geopandas", "shapely"):
    try:
        importlib.import_module(package)
    except ImportError as error:
        errors.append(f"package {package}: {error}")

# Input data
germany = os.path.join(path, "data", "Germany")
pydata = os.path.join(germany, "pydata")
files = [os.path.join(path, "generated_data_mobility_3", "GNN_data_90days_3dampings_classic1k.pickle"),
         os.path.join(path, "data_helper", "landkreis_ags_namen.csv"),
         os.path.join(germany, "mobility", "commuter_mobility.txt"),
         os.path.join(pydata, "county_current_population.json")]
files += [os.path.join(germany, "gen_mobility_new_dataset_3", f"mobility_nr_{k}.txt") for k in range(0, 1000, 5)]
missing = [file for file in files if not os.path.isfile(file)]
if missing:
    errors.append(f"{len(missing)} input files are missing, e.g. {missing[0]}")

# Settings of the notebooks that change the names of the output files
settings = {"HORIZON": "90", "TRAIN_SEED": "42", "CV_FOLD": "None", "TRAIN_MATRICES": "None",
            "SMOKE_TEST": "False"}
for name in ("Baseline", "ARMA", "WaveNet", "STAEformer", "modified_STAEformer"):
    with open(os.path.join(path, f"architectures_{name}.ipynb"), encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    source = next("".join(cell["source"]) for cell in cells if cell.get("id") == "settings")
    for key, value in settings.items():
        if re.findall(rf"^{key} = (\w+)", source, flags=re.MULTILINE) != [value]:
            errors.append(f"architectures_{name}.ipynb: {key} has to be {value}")

# GPU and disk space
if not any(error.startswith("package torch:") for error in errors):
    import torch
    if torch.cuda.is_available():
        free, total = (value / 2**30 for value in torch.cuda.mem_get_info())
        print(f"GPU: {torch.cuda.get_device_name()}, {free:.0f} of {total:.0f} GiB free")
        if free < 6:
            errors.append("less than 6 GiB of GPU memory free, stop the other programs on the GPU")
    else:
        errors.append("PyTorch finds no GPU")
free = shutil.disk_usage(path).free / 1e9
print(f"Disk: {free:.0f} GB free")
if free < 10:
    errors.append("less than 10 GB of disk space free")

# Only needed for the MEmilio simulations
try:
    from memilio.surrogatemodel.GNN import data_generation
    if "initial_state" not in inspect.signature(data_generation.run_secir_groups_simulation).parameters:
        notes.append(f"counterfactual will fail, old version of {data_generation.__file__}")
except Exception as error:
    notes.append(f"counterfactual will fail, MEmilio cannot be imported: {error}")
for name in ("cases_all_county_age_ma7.json", "county_divi_ma7.json"):
    if not os.path.isfile(os.path.join(pydata, name)):
        notes.append(f"counterfactual will fail, {name} is missing in data/Germany/pydata")

for note in notes:
    print("NOTE:", note)
for error in errors:
    print("ERROR:", error)
sys.exit(bool(errors))
EOF
    python test_review.py > /dev/null 2>&1 || echo "NOTE: test_review.py fails, start it to see the error"
    echo "Check passed."
}


if [ -f "$1/bin/activate" ]; then
    source "$1/bin/activate"
    shift
fi
cd "$(dirname "$0")" || exit 1
# The MEmilio simulations need data_generation.py of this repository
export PYTHONPATH="$PWD/pycode/memilio-surrogatemodel${PYTHONPATH:+:$PYTHONPATH}"

if [ "$1" != --run ]; then
    for step in "$@"; do
        if [[ " ${STEPS[*]} check " != *" $step "* ]]; then
            echo "Unknown step or folder without a virtual environment: $step"
            echo "Steps: ${STEPS[*]}"
            exit 2
        fi
    done
    if [ -f "$LOG" ] && ! flock -n "$LOG" true; then
        echo "A run is still active, see $LOG."
        exit 1
    fi
    check || exit 1
    if [ "$1" = check ]; then
        exit 0
    fi
    setsid nohup bash "$(basename "$0")" --run "$@" >> "$LOG" 2>&1 < /dev/null &
    echo "Started in the background. Progress: grep \"===\" $LOG"
    echo "Stop: kill -- -$!"
    exit 0
fi

# ---------------- Background process ----------------
shift
flock -n 1 || exit 1    # only one run at a time
if [ $# -eq 0 ]; then
    old="results_old/$(date '+%F_%H%M')"
    mkdir -p "$old"
    for name in results architectures_trained_weights; do
        if [ -e "$name" ]; then
            mv "$name" "$old/"
        fi
    done
    echo "=== $(date '+%F %T') complete run, earlier results and weights are in $old"
    set -- "${STEPS[@]}"
fi

failed=()
for step in "$@"; do
    echo "=== $(date '+%F %T') start $step"
    if run_step "$step"; then
        echo "=== $(date '+%F %T') done $step"
    else
        echo "=== $(date '+%F %T') FAILED $step"
        failed+=("$step")
    fi
done
echo "=== $(date '+%F %T') end, failed steps: ${failed[*]:-none}"
