"""Further trainings for the comparison of the models (optional, needs the GPU).

    python run_extra_trainings.py seeds    two more seeds (43, 44) for the three fast models
    python run_extra_trainings.py folds    grouped five-fold cross-validation of these models
    python run_extra_trainings.py sizes    learning curve with 20, 40 and 80 training matrices

STAEformer, Graph WaveNet and the modified STAEformer need about 5, 8 and 25 minutes per training.
This gives about 80 minutes for the seeds and a bit more than three hours for the folds. The epochs
of the smaller training sets are shorter, so the learning curve needs less time than the seeds.

The script runs copies of the architecture notebooks with changed settings, up to the cell that saves
the results. The notebooks themselves and the results of the thesis stay unchanged. Every run has its
own output files, e.g. results/metrics_staeformer_90days_seed43.json, and its executed notebook is
saved in results/further_runs/. Runs with existing metrics are skipped.
architectures_comparison.ipynb summarizes the runs.
"""

import os
import re
import sys

import nbformat
from nbclient import NotebookClient

path = os.getcwd()
NOTEBOOKS = {
    "staeformer": "architectures_STAEformer.ipynb",
    "graph_wavenet": "architectures_WaveNet.ipynb",
    "staeformer_m": "architectures_modified_STAEformer.ipynb",
}
RUNS = {
    "seeds": [{"TRAIN_SEED": seed} for seed in (43, 44)],
    "folds": [{"CV_FOLD": fold} for fold in (1, 2, 3, 4, 5)],
    "sizes": [{"TRAIN_MATRICES": number} for number in (20, 40, 80)],    # all 160 are the run of the thesis
}
SUFFIXES = {"TRAIN_SEED": "seed", "CV_FOLD": "fold", "TRAIN_MATRICES": "matrices"}    # as RUN_TAG in the notebooks


def run_notebook(model, settings):
    """Train one model with other settings and save the executed copy of its notebook."""
    suffix = "".join(f"_{SUFFIXES[name]}{value}" for name, value in settings.items())
    run = f"{model}_90days{suffix}"
    if os.path.isfile(os.path.join(path, "results", f"metrics_{run}.json")):
        print(f"{run}: skipped, the metrics already exist")
        return

    nb = nbformat.read(os.path.join(path, NOTEBOOKS[model]), as_version=4)
    ids = [cell.get("id") for cell in nb.cells]
    nb.cells = nb.cells[:ids.index("save") + 1]    # without the NPI tests, which use the weights of the thesis
    cell = nb.cells[ids.index("settings")]
    # The test predictions of these runs are not needed (about 700 MB per run)
    for name, value in {"TRAIN": True, "SAVE_PREDICTIONS": False, **settings}.items():
        cell.source, count = re.subn(rf"^{name} = \w+", f"{name} = {value}", cell.source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected one line '{name} = ...' in the settings of {NOTEBOOKS[model]}.")

    print(f"{run}: training started", flush=True)
    NotebookClient(nb, timeout=None, resources={"metadata": {"path": path}}).execute()
    directory = os.path.join(path, "results", "further_runs")
    os.makedirs(directory, exist_ok=True)
    nbformat.write(nb, os.path.join(directory, f"{run}.ipynb"))
    print(f"{run}: done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in RUNS:
        sys.exit(__doc__)
    for run_settings in RUNS[sys.argv[1]]:
        for model_name in NOTEBOOKS:
            run_notebook(model_name, run_settings)
