"""Paired comparison of the models on the test samples.

All models predict the same 100 test samples, so two models can be compared sample by sample.
Five samples share one mobility matrix and are not independent of each other. The uncertainty
is therefore estimated with a bootstrap over the 20 test matrices: the matrices are drawn with
replacement, and every drawn matrix contributes all of its samples. The interval covers the
choice of the test matrices. It does not cover the random initialization of the models, for
which run_extra_trainings.py trains further runs.

With only 20 groups, the usual percentile interval is too narrow. The expanded percentile
interval corrects this with the quantiles of the t distribution (T. C. Hesterberg, What
Teachers Should Know About the Bootstrap, The American Statistician 69(4), 2015,
doi:10.1080/00031305.2015.1089789).

The input is the table of make_sample_table() in utilities/evaluation.py, saved by the
architecture notebooks as results/errors_sample_<run>.csv. No training and no dataset is needed.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

N_RESAMPLES = 10_000
LEVEL = 0.95
SEED = 42


def bootstrap_means(values, groups, n_resamples=N_RESAMPLES, seed=SEED):
    """Means of the columns of values [n, k] in every resample of the groups -> [n_resamples, k]."""
    values = np.asarray(values, dtype=np.float64)
    ids, group = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.zeros((len(ids), values.shape[1]))
    np.add.at(sums, group, values)
    counts = np.bincount(group)
    drawn = np.random.default_rng(seed).integers(len(ids), size=(n_resamples, len(ids)))
    return sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1, keepdims=True)


def interval_bounds(n_groups, level=LEVEL):
    """Quantiles of the resampled values for the expanded percentile interval."""
    t = stats.t.ppf((1 + level) / 2, n_groups - 1)
    upper = stats.norm.cdf(np.sqrt(n_groups / (n_groups - 1)) * t)
    return 1 - upper, upper


def paired_comparison(errors_a, errors_b, metric="MAPE (%)", n_resamples=N_RESAMPLES,
                      level=LEVEL, seed=SEED):
    """Compare model A with model B on the same test samples.

    errors_a, errors_b: tables of make_sample_table(). Returns the number of samples on which
    model A has the smaller error, the mean errors, the difference A - B and the relative
    difference 100 * (A / B - 1), each with its bootstrap interval.
    """
    a = errors_a.set_index("sample").sort_index()
    b = errors_b.set_index("sample").sort_index()
    if not a.index.equals(b.index) or not a["matrix_id"].equals(b["matrix_id"]):
        raise ValueError("The two models were not evaluated on the same test samples.")

    a_error, b_error = a[metric].to_numpy(dtype=np.float64), b[metric].to_numpy(dtype=np.float64)
    if not (np.isfinite(a_error).all() and np.isfinite(b_error).all()):
        raise ValueError(f"{metric} is not finite for every test sample.")

    a_better = a_error < b_error
    means = bootstrap_means(np.column_stack((a_error, b_error, 100 * a_better)), a["matrix_id"],
                            n_resamples, seed)
    bounds = interval_bounds(a["matrix_id"].nunique(), level)
    result = {
        "samples": len(a),
        "matrices": a["matrix_id"].nunique(),
        "A better (samples)": int(a_better.sum()),
        "A": a_error.mean(),
        "B": b_error.mean(),
    }
    for name, value, resampled in (
        ("A better (%)", 100 * a_better.mean(), means[:, 2]),
        ("A - B", a_error.mean() - b_error.mean(), means[:, 0] - means[:, 1]),
        ("A / B - 1 (%)", 100 * (a_error.mean() / b_error.mean() - 1),
         100 * (means[:, 0] / means[:, 1] - 1)),
    ):
        low, high = np.quantile(resampled, bounds)
        result.update({name: value, f"{name}, low": low, f"{name}, high": high})
    return result


def comparison_table(sample_errors, metric="MAPE (%)", **options):
    """Paired comparison of all pairs of models, the model with the smaller mean error is A.

    sample_errors: {label: table of make_sample_table()}. In the column "separated", the
    bootstrap interval of the difference does not contain zero.
    """
    ranked = sorted(sample_errors, key=lambda label: sample_errors[label][metric].mean())
    rows = []
    for a, b in combinations(ranked, 2):
        row = paired_comparison(sample_errors[a], sample_errors[b], metric, **options)
        rows.append({"Model A": a, "Model B": b, **row,
                     "separated": row["A - B, high"] < 0 or row["A - B, low"] > 0})
    return pd.DataFrame(rows)


def comparison_latex(table, digits=2):
    """Rows of a LaTeX table (booktabs) from comparison_table()."""
    def number(value, decimals):
        return f"{round(value, decimals) + 0.0:.{decimals}f}"    # + 0.0 turns -0.0 into 0.0

    def interval(row, name, decimals):
        low, high = number(row[f"{name}, low"], decimals), number(row[f"{name}, high"], decimals)
        return f"${number(row[name], decimals)}$ & $[{low},\\ {high}]$"

    lines = [r"\begin{tabular}{llrrlrl}", r"\toprule",
             r"Model A & Model B & A better & \multicolumn{2}{l}{Difference A $-$ B}"
             r" & \multicolumn{2}{l}{Relative difference (\%)} \\", r"\midrule"]
    for _, row in table.iterrows():
        lines.append(f"{row['Model A']} & {row['Model B']} & {row['A better (samples)']} of {row['samples']} & "
                     + interval(row, "A - B", digits) + " & " + interval(row, "A / B - 1 (%)", 1) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
