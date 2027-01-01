#############################################################################
# Runtime measurement of the mechanistic model
#
# Separate from the data generation in data_generation.py:
#   - The graph is created only once and used for all runs.
#   - The trajectories (tensors) are not stored, only the runtime of each run.
#   - Only the simulation itself is timed (sim.advance).
#
# Start from the folder memilio:  python runtime_measurement.py
#############################################################################
import os
import random

import numpy as np

import memilio.simulation as mio
import memilio.surrogatemodel.utils.dampings as dampings
from memilio.surrogatemodel.GNN import data_generation
from memilio.surrogatemodel.GNN.data_generation import (
    get_graph, run_secir_groups_simulation)

# The old data_generation.py also times the preparation by GraphParameterStudy
if hasattr(data_generation, "GraphParameterStudy"):
    raise ImportError(
        f"Old version of data_generation.py: {data_generation.__file__}\n"
        "Replace this file by the new data_generation.py.")


def _reset_dampings(graph):
    """Removes the dampings (NPIs) of the previous run from all nodes.

    The graph is used for all runs. Without the reset, the dampings of all
    previous runs would stay active.

    :param graph: ModelGraph whose dampings are removed.

    """
    for node_idx in range(graph.num_nodes):
        model = graph.get_node(node_idx).property
        model.parameters.ContactPatterns.cont_freq_mat.clear_dampings()


def measure_runtime(num_runs, data_dir, input_width, label_width,
                    start_date, end_date, damping_method="classic",
                    max_number_damping=3,
                    mobility_file="commuter_mobility.txt", num_groups=6,
                    within_group_variation=True):
    """Measures the runtime of the simulation without generating a dataset.

    The graph is created once. For each run, only the initial conditions and
    the dampings are drawn again. The trajectories are discarded after each
    run, so that the memory usage does not grow with the number of runs.

    :param num_runs: Number of measured simulation runs.
    :param data_dir: Root directory of the input data (population, contacts, mobility).
    :param input_width: Number of input days.
    :param label_width: Number of prediction days.
    :param start_date: Simulation start date.
    :param end_date: Simulation end date (used for set_nodes function).
    :param damping_method: Method for generating the dampings: "classic", "active", "random".
    :param max_number_damping: Number of dampings per simulation.
    :param mobility_file: Filename of the mobility matrix (in data_dir/Germany/mobility/).
    :param num_groups: Number of age groups.
    :param within_group_variation: Whether to vary the initial conditions per district and age group.
    :returns: Array with the runtime of each measured run in seconds.

    """
    mio.set_log_level(mio.LogLevel.Error)

    total_days = label_width + input_width - 1
    mobility_path = os.path.join(
        data_dir, "Germany", "mobility", mobility_file)

    # Create the graph once, before the measurement
    graph = get_graph(num_groups, data_dir,
                      mobility_path, start_date, end_date)

    runtimes = []
    for run_idx in range(num_runs + 1):
        damping_days, damping_factors = [], []
        if max_number_damping > 0:
            damping_days, damping_factors = dampings.generate_dampings(
                total_days, max_number_damping, method=damping_method,
                min_distance=2, min_damping_day=2)

        # Keep only the runtime, the trajectories are discarded
        _reset_dampings(graph)
        runtime = run_secir_groups_simulation(
            total_days, damping_days, damping_factors, graph,
            within_group_variation, num_groups)[3]

        # The first run is a warm-up run and not counted
        if run_idx > 0:
            runtimes.append(runtime)
            print(f"Run {run_idx}/{num_runs}: {runtime:.3f}s", flush=True)

    return np.array(runtimes)


def main():
    """Measures the runtime with the settings of the dataset."""
    # Same initial conditions and dampings in every call of the script
    random.seed(10)
    np.random.seed(10)

    path = os.getcwd()
    path_data = os.path.join(path, "data")
    path_output = os.path.join(path, "runtime_measurement.txt")

    runtimes = measure_runtime(
        num_runs=100,
        data_dir=path_data,
        input_width=5,
        label_width=90,
        start_date=mio.Date(2020, 10, 1),
        end_date=mio.Date(2021, 10, 31)
    )

    print(f"\nRuntime of the simulation ({len(runtimes)} runs):")
    print(f"  Mean:               {np.mean(runtimes):.3f}s")
    print(f"  Median:             {np.median(runtimes):.3f}s")
    print(f"  Standard deviation: {np.std(runtimes, ddof=1):.3f}s")

    np.savetxt(path_output, runtimes, fmt="%.6f",
               header="Runtime of each run in seconds")
    print(f"\nRuntimes saved to: {path_output}")


if __name__ == "__main__":
    main()
