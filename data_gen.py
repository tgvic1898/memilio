"""Generate a dataset with the settings of the thesis.

1000 simulations with 5 input days, 90 forecast days and 3 NPIs. Every 5 consecutive simulations
share one perturbed mobility matrix. Run it in the project directory: python data_gen.py

The seed makes a new dataset reproducible. The dataset of the thesis was generated without a seed,
so this script gives other random numbers. It therefore writes to a new directory and does not
overwrite generated_data_mobility_3. The matrices are saved in data/Germany/gen_mobility_<time>.
"""
import os

import memilio.simulation as mio
from memilio.surrogatemodel.GNN import data_generation

SEED = 42

path = os.getcwd()
path_data = os.path.join(path, "data")
path_output = os.path.join(path, f"generated_data_mobility_seed{SEED}")

data = data_generation.generate_data(
    num_runs=1000,
    data_dir=path_data,
    output_path=path_output,
    input_width=5,
    label_width=90,
    start_date=mio.Date(2020, 10, 1),
    end_date=mio.Date(2021, 10, 31),
    mobility_file="commuter_mobility.txt",  # or commuter_mobility_2022.txt
    transform=True,
    save_data=True,
    sample=5,
    damping_method="classic",
    mobility_sigma=0.15,
    seed=SEED,
)
