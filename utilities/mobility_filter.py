"""Mobility filter of MEmilio for the surrogate models.

MEmilio only creates an edge from district i to district j if

    W[i, j] / P_work[i] > 4e-5

(set_edges in cpp/memilio/mobility/graph.h). P_work[i] is the population of the origin
district i, weighted with the commuting weights (0, 0, 1, 1, 0.33, 0) of the six age groups
(set_edges in pycode/memilio-simulation/.../bindings/models/osecir.cpp). The simulations of
the dataset therefore only use the flows that pass this filter.

filter_mobility() applies the same rule to an unfiltered matrix. Use it on the raw commuter
counts, i.e. before log1p or any other normalization:

    W = filter_mobility(np.loadtxt(MOBILITY_PATH))

Check the matrices of the dataset (run in the project directory):
    python -m utilities.mobility_filter
"""

import json
from functools import lru_cache
import os 

import numpy as np

path = os.getcwd()   # memilio

# population of the districts, same file as in the notebooks and in the data generation
COUNTY_JSON = os.path.join(path, "data", "Germany", "pydata", "county_current_population.json")
EDGE_THRESHOLD = 4e-5   # threshold s in graph.h


def working_population(county_json=COUNTY_JSON):
    """P_work of every district, in the order of the rows of W."""
    with open(county_json, encoding="utf-8-sig") as file:
        districts = json.load(file)

    def people(age_band):
        return np.array([district[age_band] for district in districts], dtype=np.float64)

    # As in MEmilio, the age bands of the file are split evenly over their years:
    # 2/3 of "50-64" belongs to 35-59 and 1/3 to 60-79, 1/5 of ">74" (75-99) belongs to 60-79.
    age_15_59 = (people("15-17 years") + people("18-24 years") + people("25-29 years")
                 + people("30-39 years") + people("40-49 years") + 2 / 3 * people("50-64 years"))
    age_60_79 = people("50-64 years") / 3 + people("65-74 years") + people(">74 years") / 5
    return 1.0 * age_15_59 + 0.33 * age_60_79


def filter_mobility(W, county_json=COUNTY_JSON, threshold=EDGE_THRESHOLD):
    """Copy of the commuter matrix W in which all flows without an edge in MEmilio are zero.

    The diagonal is set to zero as well, because self-loops are excluded (w_kk = 0).
    """
    W = np.array(W, dtype=np.float64)
    p_work = working_population(county_json)
    if W.shape != (p_work.size, p_work.size):
        raise ValueError(f"W has the shape {W.shape}, expected ({p_work.size}, {p_work.size}).")
    W[W / p_work[:, None] <= threshold] = 0.0
    np.fill_diagonal(W, 0.0)
    return W


if __name__ == "__main__":
    MOBILITY_PATH = os.path.join(path, "data", "Germany", "mobility", "commuter_mobility.txt")
    MOBILITY_DIR = os.path.join(path, "data", "Germany", "gen_mobility_new_dataset_3")

    W = filter_mobility(np.loadtxt(MOBILITY_PATH))
    print(f"Reference matrix: {np.count_nonzero(W):,} edges after the filter")

    edges = []
    for filename in os.listdir(MOBILITY_DIR):
        if filename.startswith("mobility_nr_"):
            W_gen = filter_mobility(np.loadtxt(os.path.join(MOBILITY_DIR, filename)))
            edges.append(np.count_nonzero(W_gen))
    print(f"{len(edges)} generated matrices: min {min(edges):,}, max {max(edges):,}, mean {np.mean(edges):,.2f}")

