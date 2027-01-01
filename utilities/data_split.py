"""Create reproducible sample indices with disjoint mobility matrix groups.

split_by_mobility() is the split of the thesis (group partitioning). The matrices are
divided at random into 80 % training, 10 % validation and 10 % test matrices. All samples
that were simulated with the same matrix belong to the same set.
split_cv_fold() derives the splits of a grouped cross-validation from it, and
reduce_training_set() gives smaller training sets for a learning curve.

Example (run in the project directory):
    python -m utilities.data_split /path/to/dataset.pickle \
        --q 5 --mobility-dir /path/to/data/Germany/gen_mobility_new_dataset_3 \
        --output split_indices.npz

The pickle file contains a dictionary with at least `inputs` and `labels`.
The mobility matrices are stored separately as mobility_nr_0.txt,
mobility_nr_5.txt, mobility_nr_10.txt, and so on. The code assumes that every
q consecutive samples share the same matrix. Sample and matrix group indices
are zero-based.
"""

import argparse
import os
import pickle

import numpy as np


def split_by_mobility(n_samples, q=5, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split matrix groups and return the corresponding original sample indices."""
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer.")
    if not isinstance(q, (int, np.integer)) or q <= 0:
        raise ValueError("q must be a positive integer.")
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1:
        raise ValueError("A positive share must remain for the test set.")

    # The Python index i corresponds to the mathematical index k = i + 1.
    # Accordingly, i // q corresponds to the matrix index ceil(k / q) - 1.
    matrix_id_per_sample = np.arange(n_samples, dtype=np.int64) // q
    matrix_ids = np.unique(matrix_id_per_sample)
    n_matrices = len(matrix_ids)

    if n_matrices < 3:
        raise ValueError("At least three matrix groups are needed for the three sets.")

    shuffled = np.random.default_rng(seed).permutation(matrix_ids)

    # Ensure each split contains at least one matrix group, even for small datasets.
    n_train = min(max(int(train_ratio * n_matrices), 1), n_matrices - 2)
    n_val = min(max(int(val_ratio * n_matrices), 1), n_matrices - n_train - 1)

    train_matrix_ids = shuffled[:n_train]
    val_matrix_ids = shuffled[n_train:n_train + n_val]
    test_matrix_ids = shuffled[n_train + n_val:]
    return _split_dict(matrix_id_per_sample, train_matrix_ids, val_matrix_ids, test_matrix_ids,
                       q, seed)


def _split_dict(matrix_id_per_sample, train_matrix_ids, val_matrix_ids, test_matrix_ids, q, seed):
    """Collect the matrices of the three sets and the indices of their samples."""
    def samples_for(ids):
        return np.flatnonzero(np.isin(matrix_id_per_sample, ids))

    return {
        "train_idx": samples_for(train_matrix_ids),
        "val_idx": samples_for(val_matrix_ids),
        "test_idx": samples_for(test_matrix_ids),
        "matrix_id_per_sample": matrix_id_per_sample,
        # The file number is the group's first sample index, not its group ID.
        "matrix_file_nr_per_sample": matrix_id_per_sample * q,
        "train_matrix_ids": train_matrix_ids,
        "val_matrix_ids": val_matrix_ids,
        "test_matrix_ids": test_matrix_ids,
        "train_matrix_file_nrs": train_matrix_ids * q,
        "val_matrix_file_nrs": val_matrix_ids * q,
        "test_matrix_file_nrs": test_matrix_ids * q,
        "q": np.array(q, dtype=np.int64),
        "seed": np.array(seed, dtype=np.int64),
        "n_samples": np.array(len(matrix_id_per_sample), dtype=np.int64),
    }


def cv_matrix_groups(split, n_folds=5):
    """Divide the training and validation matrices into n_folds groups at random.

    The test matrices stay out, so that the final test set is never used for training. For
    the 180 matrices of the thesis this gives five groups of 36 matrices.
    """
    matrix_ids = np.concatenate([np.sort(split["train_matrix_ids"]), np.sort(split["val_matrix_ids"])])
    if not isinstance(n_folds, (int, np.integer)) or not 2 <= n_folds <= len(matrix_ids):
        raise ValueError(f"n_folds must be an integer between 2 and {len(matrix_ids)}.")
    # A seed of its own, so that the groups do not depend on the shuffling of the split.
    shuffled = np.random.default_rng(int(split["seed"]) + 1).permutation(matrix_ids)
    return np.array_split(shuffled, n_folds)


def split_cv_fold(split, fold, n_folds=5):
    """Split of fold 1, ..., n_folds of the grouped cross-validation.

    The matrices of this fold form the validation set, the other folds the training set. The
    test set is the one of the original split. Returns the same keys as split_by_mobility().
    """
    groups = cv_matrix_groups(split, n_folds)
    if not isinstance(fold, (int, np.integer)) or not 1 <= fold <= n_folds:
        raise ValueError(f"fold must be an integer between 1 and {n_folds}.")
    train_matrix_ids = np.concatenate([ids for i, ids in enumerate(groups, start=1) if i != fold])
    return _split_dict(split["matrix_id_per_sample"], train_matrix_ids, groups[fold - 1],
                       split["test_matrix_ids"], int(split["q"]), int(split["seed"]))


def reduce_training_set(split, n_matrices):
    """Keep only the first n_matrices training matrices, for a learning curve.

    The matrices are in the random order of the split, so a smaller training set is always part
    of a larger one. The validation and the test set stay the same. Returns the same keys as
    split_by_mobility().
    """
    available = len(split["train_matrix_ids"])
    if not isinstance(n_matrices, (int, np.integer)) or not 1 <= n_matrices <= available:
        raise ValueError(f"n_matrices must be an integer between 1 and {available}.")
    return _split_dict(split["matrix_id_per_sample"], split["train_matrix_ids"][:n_matrices],
                       split["val_matrix_ids"], split["test_matrix_ids"], int(split["q"]), int(split["seed"]))


def mobility_path(mobility_dir, sample_index, q=5):
    """Return the matrix path for an original zero-based sample index."""
    if not isinstance(sample_index, (int, np.integer)) or sample_index < 0:
        raise ValueError("sample_index must be a nonnegative integer.")
    if not isinstance(q, (int, np.integer)) or q <= 0:
        raise ValueError("q must be a positive integer.")
    file_nr = (int(sample_index) // int(q)) * int(q)
    return os.path.join(mobility_dir, f"mobility_nr_{file_nr}.txt")


def load_mobility_matrix(mobility_dir, sample_index, q=5, expected_nodes=None):
    """Load the text matrix associated with the original sample index."""
    path = mobility_path(mobility_dir, sample_index, q)
    matrix = np.loadtxt(path)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{path} does not contain a square matrix: {matrix.shape}")
    if expected_nodes is not None and matrix.shape != (expected_nodes, expected_nodes):
        raise ValueError(
            f"{path}: shape {matrix.shape}, expected ({expected_nodes}, {expected_nodes})."
        )
    return matrix


def missing_mobility_files(mobility_dir, split):
    """List the matrix files required by the split that do not exist."""
    q = int(split["q"])
    matrix_ids = np.unique(split["matrix_id_per_sample"])
    paths = (mobility_path(mobility_dir, int(matrix_id) * q, q) for matrix_id in matrix_ids)
    return [path for path in paths if not os.path.isfile(path)]


def load_dataset(path):
    """Load the dataset and check the lengths of its known sample fields."""
    with open(path, "rb") as file:
        data = pickle.load(file)

    if not isinstance(data, dict):
        raise ValueError("The pickle file must contain a dictionary.")
    if "inputs" not in data or "labels" not in data:
        raise ValueError("The dictionary must contain 'inputs' and 'labels'.")

    n_samples = len(data["inputs"])
    for key in ("labels", "damping_day", "damping_coeff", "contact_matrix"):
        if key in data and len(data[key]) != n_samples:
            raise ValueError(f"'{key}' does not contain exactly {n_samples} samples.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="path of the pickle file")
    parser.add_argument("--q", type=int, default=5, help="samples per matrix")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mobility-dir",
        help="optional: folder with mobility_nr_*.txt, checked for missing files",
    )
    parser.add_argument("--output", default="split_indices.npz")
    args = parser.parse_args()

    if args.mobility_dir is not None and not os.path.isdir(args.mobility_dir):
        raise NotADirectoryError(f"Mobility folder not found: {args.mobility_dir}")

    data = load_dataset(args.dataset)
    split = split_by_mobility(
        len(data["inputs"]), args.q, args.train_ratio, args.val_ratio, args.seed
    )

    if args.mobility_dir is not None:
        missing = missing_mobility_files(args.mobility_dir, split)
        if missing:
            preview = "\n".join(str(path) for path in missing[:5])
            raise FileNotFoundError(
                f"{len(missing)} matrix files are missing, for example:\n{preview}"
            )
        print("All required matrix files are available.")

    print(f"Samples: {len(data['inputs'])}")
    for name in ("train", "val", "test"):
        print(
            f"{name:5s}: {len(split[name + '_idx']):5d} samples, "
            f"{len(split[name + '_matrix_ids']):4d} matrices"
        )

    # Use exclusive creation mode to prevent accidental overwriting.
    with open(args.output, "xb") as output:
        np.savez(output, **split)
    print(f"Indices saved: {args.output}")


if __name__ == "__main__":
    main()
