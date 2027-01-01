# Graph neural network surrogate models for spatially resolved models in computational epidemiology

Code of the master's thesis by Timur Gareev, University of Cologne, in cooperation with the German
Aerospace Center (DLR).

Evaluating many scenarios with a spatially resolved epidemiological model is computationally expensive.
This project trains neural networks as fast surrogates for the ODE-based SECIR metapopulation model of
[MEmilio](https://github.com/SciCompMod/memilio), which couples the 400 German districts through
commuter mobility. A surrogate model receives the first 5 days of a simulation and predicts the
following 90 days in one forward pass, for 8 compartments and 6 age groups in every district.

The dataset contains 1000 simulations with random initial states, three non-pharmaceutical
interventions (NPIs) per simulation and 200 randomly perturbed commuter matrices. The data are split
by commuter matrix, so the models are tested on matrices that do not occur in the training set.

## Models

All models use the same split, normalization, training settings and evaluation.

| Model | NPI input | Mobility input | Notebook |
| --- | --- | --- | --- |
| GCN ([Kipf and Welling, 2017](https://arxiv.org/abs/1609.02907)) | days, reduction factors, contact matrices | fixed binary graph | `architectures_Baseline.ipynb` |
| ARMAConv ([Schmidt et al., 2026](https://doi.org/10.1038/s41598-026-39431-5)) | days, reduction factors, contact matrices | fixed binary graph | `architectures_ARMA.ipynb` |
| Graph WaveNet ([Wu et al., 2019](https://doi.org/10.24963/ijcai.2019/264)) | none | fixed weighted graph and a learned graph | `architectures_WaveNet.ipynb` |
| STAEformer ([Liu et al., 2023](https://doi.org/10.1145/3583780.3615160)) | none | none | `architectures_STAEformer.ipynb` |
| Modified STAEformer (this thesis) | days, reduction factors | commuter matrix of each simulation | `architectures_modified_STAEformer.ipynb` |

The fixed graphs are built from the unperturbed commuter matrix. As in MEmilio, very small commuter
flows are removed from all matrices (`utilities/mobility_filter.py`).

## Repository

This repository is a fork of MEmilio. The code of the thesis is in these files:

| Path | Content |
| --- | --- |
| `data_gen.py` | generates a dataset with the settings of the thesis |
| `pycode/memilio-surrogatemodel/` | data generation of MEmilio (`GNN/data_generation.py`) with perturbed commuter matrices, adapted initial states and a random seed |
| `mobility_matrices.ipynb` | analysis of the commuter matrices |
| `mem_sim.ipynb` | analysis of the dataset and naive baselines |
| `architectures/` | code of the models |
| `architectures_comparison.ipynb` | comparison of all models |
| `utilities/` | split, normalization, mobility filter, evaluation and plot style |
| `run_extra_trainings.py`, `run_review.sh` | optional further trainings and experiments |
| `pycode/examples/plot/python_codes_skalierung.py` | maps of the compartments in all districts |

## Data

The following data are not part of the repository and have to be placed in these folders:

| Path | Content |
| --- | --- |
| `data/Germany/pydata/` | population, case and ICU data, see `pycode/memilio-epidata` |
| `data/Germany/mobility/commuter_mobility.txt` | unperturbed commuter matrix |
| `data/Germany/gen_mobility_new_dataset_3/` | perturbed commuter matrices |
| `generated_data_mobility_3/` | dataset with the simulations |
| `tools/vg2500_12-31.utm32s.shape/` | district boundaries (BKG, VG2500) for the maps |

`python data_gen.py` generates a new dataset from the first two entries and prints where it is saved.
Rename the two new folders as in the table before running the notebooks. The dataset of the thesis was
generated without a seed, so a new dataset contains different simulations.

## Usage

All commands are run from the root folder of the repository (Python 3.12, GPU recommended).

```bash
pip install memilio-simulation
pip install -e pycode/memilio-epidata -e pycode/memilio-surrogatemodel -e pycode/memilio-plot
pip install torch==2.14.1 torch_geometric==2.8.0 jupyter

bash run_notebooks.sh    # runs all notebooks one after another
```

By default (`TRAIN = False`), the model notebooks load the weights and training logs of an earlier run
from `architectures_trained_weights/` and `results/`. Set `TRAIN = True` in the settings cell to train a
model, or `SMOKE_TEST = True` to test the pipeline with one epoch.

## License

MEmilio is published under the Apache License 2.0 (`LICENSE.txt`). If you use it, please cite
[Bicker et al. (2026)](https://doi.org/10.1038/s41598-026-66481-6).
