"""
Evaluation of the test predictions, identical for the naive baselines and all architectures.

mem_sim_final.ipynb evaluates the naive baselines with these functions, the architecture
notebooks evaluate the trained models. The tables per age group and compartment, district,
forecast day and sample are computed from the same error sums as the overall metrics.

All functions expect arrays of shape [samples, forecast days, districts, 48] on the
log1p scale and evaluate them on the original population scale (expm1).
The colours of the figures come from utilities/plot_style.py.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from .plot_style import (
    BLUE, GREY, HEATMAP, INK, LIGHT_BLUE, MODEL_STYLES, PRINT_STYLE, TEAL, TEXT_WIDTH,
    compartment_label, series_style, short_number,
)


# =============================================================================
# Scalar error measures
# =============================================================================
def relative_l2_error(y_true, y_pred):
    numerator = np.linalg.norm(y_true - y_pred)
    denominator = np.linalg.norm(y_true)

    return (numerator / denominator) * 100


def mape(y_true, y_pred, threshold=0):
    """
    Calculate MAPE for true values above the threshold.
    y_true: true_labels
    y_pred: pred_labels
    threshold: value that filters all values smaller than threshold
    """
    mask = y_true > threshold
    val = np.mean(
        np.abs(y_pred[mask] - y_true[mask])
        / y_true[mask]
    ) * 100
    return val


def mse(y_true, y_pred):
    """
    Calculate the mean squared error.
    y_true: true_labels
    y_pred: pred_labels
    """
    return np.mean((y_true - y_pred) ** 2)


def mae(y_true, y_pred):
    """
    Calculate the mean absolute error.
    y_true: true_labels
    y_pred: pred_labels
    """
    return np.mean(np.abs(y_true - y_pred))


# =============================================================================
# Error sums, overall, group and district tables
# =============================================================================
# Each age group contains eight compartments.
AGE_GROUPS = ["0–4", "5–14", "15–34", "35–59", "60–79", "80+"]
COMPARTMENTS = ["S", "E", "I_NS", "I_Sy", "I_Sev", "I_Cr", "R", "D"]

METRICS = ("MAE", "MSE", "MAPE")
SUM_KEYS = {"MAE": "absolute", "MSE": "squared", "MAPE": "percentage"}
METRIC_COLUMNS = {"MAE": "MAE", "MSE": "MSE", "MAPE": "MAPE (%)"}


def safe_divide(numerator, denominator):
    # Return NaN wherever the denominator is zero.
    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    )
    out = np.full(numerator.shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


def compute_results(Y_test, Y_pred_log, batch_size=25, mape_threshold=0):
    """Compute error sums from log1p arrays on the original population scale."""

    # Expected shape: (samples, forecast days, districts, features).
    if len(Y_test.shape) != 4 or tuple(Y_test.shape) != tuple(Y_pred_log.shape):
        raise ValueError("Y_test and Y_pred_log must have the same four-dimensional shape.")

    n, horizon, districts, features = map(int, Y_test.shape)
    na, nc = len(AGE_GROUPS), len(COMPARTMENTS)

    # Check the data dimensions and function parameters.
    if min(n, horizon, districts) == 0 or features != na * nc:
        raise ValueError(f"Expected nonempty arrays with {na * nc} features.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not np.isfinite(mape_threshold) or mape_threshold < 0:
        raise ValueError("mape_threshold must be nonnegative and finite.")

    # Store error sums across districts for each sample, day, age, and compartment.
    shape = (n, horizon, na, nc)
    sample = {key: np.zeros(shape, dtype=np.float64)
              for key in ("absolute", "squared", "percentage")}
    sample["valid"] = np.zeros(shape, dtype=np.int32)

    # Store error sums across samples and days for each district, age, and compartment.
    regional = {key: np.zeros((districts, na, nc), dtype=np.float64)
                for key in ("absolute", "squared", "percentage")}
    regional["valid"] = np.zeros((districts, na, nc), dtype=np.int64)

    # Store true and predicted values summed across districts.
    age_true = np.zeros(shape, dtype=np.float64)
    age_pred = np.zeros(shape, dtype=np.float64)

    # Process one forecast day and one batch of samples at a time.
    for day in range(horizon):
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            batch_shape = (stop - start, districts, na, nc)

            # Reverse the log1p transformation and separate age groups and compartments.
            with np.errstate(over="raise", invalid="raise"):
                y = np.expm1(np.asarray(Y_test[start:stop, day], dtype=np.float64)).reshape(batch_shape)
                pred = np.expm1(np.asarray(Y_pred_log[start:stop, day], dtype=np.float64)).reshape(batch_shape)

            if not np.isfinite(y).all() or not np.isfinite(pred).all():
                raise ValueError("The transformed data contain non-finite values.")

            # Calculate absolute and squared errors.
            error = pred - y
            absolute = np.abs(error)
            squared = error ** 2

            # Calculate percentage errors only for targets above the threshold.
            valid = y > mape_threshold
            percentage = np.zeros_like(y)
            np.divide(absolute, y, out=percentage, where=valid)

            # Sum across districts for each sample and across samples for each district.
            for key, values in (("absolute", absolute), ("squared", squared),
                                ("percentage", percentage), ("valid", valid)):
                sample[key][start:stop, day] = values.sum(axis=1)
                regional[key] += values.sum(axis=0)

            age_true[start:stop, day] = y.sum(axis=1)
            age_pred[start:stop, day] = pred.sum(axis=1)

        # Report progress every ten days and after the final day.
        if (day + 1) % 10 == 0 or day + 1 == horizon:
            print(f"Evaluated forecast days: {day + 1}/{horizon}")

    return {"shape": (n, horizon, districts, features), "threshold": mape_threshold,
            "sample": sample, "district": regional,
            "age_true": age_true, "age_pred": age_pred}


def metrics_overall(results):
    # Calculate metrics across all samples, days, districts, and features.
    n, h, d, f = results["shape"]
    sums = {k: v.sum() for k, v in results["district"].items()}

    return pd.DataFrame([{
        "MAE": sums["absolute"] / (n * h * d * f),
        "MSE": sums["squared"] / (n * h * d * f),
        "MAPE (%)": float(100 * safe_divide(sums["percentage"], sums["valid"])),
        "MAPE included (%)": 100 * sums["valid"] / (n * h * d * f),
    }])


def make_group_table(results):
    # Calculate metrics for each combination of age group and compartment.
    n, h, d, _ = results["shape"]
    group = {k: v.sum(axis=0) for k, v in results["district"].items()}
    rows = []

    for a, age in enumerate(AGE_GROUPS):
        for c, comp in enumerate(COMPARTMENTS):
            row = {"age_group": age, "compartment": comp}

            for metric in METRICS:
                key = SUM_KEYS[metric]

                # MAPE uses only valid targets, MAE and MSE use all targets.
                denominator = group["valid"][a, c] if metric == "MAPE" else n * h * d
                factor = 100 if metric == "MAPE" else 1

                row[METRIC_COLUMNS[metric]] = float(
                    factor * safe_divide(group[key][a, c], denominator)
                )

                # Share of the total error sum attributed to this group.
                row[f"{metric}_contribution (%)"] = float(
                    100 * safe_divide(group[key][a, c], group[key].sum())
                )

            rows.append(row)

    return pd.DataFrame(rows)


def make_compartment_table(results):
    # Calculate metrics for each compartment over all age groups. The last row covers all compartments.
    n, h, d, _ = results["shape"]
    sums = {k: v.sum(axis=(0, 1)) for k, v in results["district"].items()}
    sums = {k: np.append(v, v.sum()) for k, v in sums.items()}
    entries = n * h * d * len(AGE_GROUPS) * np.array([1] * len(COMPARTMENTS) + [len(COMPARTMENTS)])
    table = pd.DataFrame({"compartment": COMPARTMENTS + ["All"]})

    for metric in METRICS:
        key = SUM_KEYS[metric]

        # MAPE uses only valid targets, MAE and MSE use all targets.
        denominator = sums["valid"] if metric == "MAPE" else entries
        factor = 100 if metric == "MAPE" else 1
        table[METRIC_COLUMNS[metric]] = factor * safe_divide(sums[key], denominator)

        # Share of the total error sum attributed to this compartment.
        table[f"{metric}_contribution (%)"] = 100 * safe_divide(sums[key], sums[key][-1])

    return table


def district_matrices(results, district_idx):
    # Calculate one metric matrix per district, with age groups and compartments.
    n, h, d, _ = results["shape"]

    if not 0 <= district_idx < d:
        raise ValueError("Invalid district index.")

    regional = results["district"]

    return {
        "MAE": regional["absolute"][district_idx] / (n * h),
        "MSE": regional["squared"][district_idx] / (n * h),
        "MAPE": 100 * safe_divide(
            regional["percentage"][district_idx],
            regional["valid"][district_idx]
        ),
    }


def load_district_labels(population_json, names_csv, n_districts, tensor_ids=None):
    """Match county IDs to names without changing the order of the tensor axis.

    The district axis of the tensors has the order of the rows of population_json.
    MEmilio reads the county IDs from this file in this order (get_node_ids in
    cpp/memilio/io/epi_data.cpp) and creates one node per ID (set_nodes in
    cpp/memilio/mobility/graph.h). The results are returned in the order of the nodes, and
    set_edges in the same file uses the row and the column of the mobility matrix as
    indices of the nodes. Pass tensor_ids only if a tensor has another order.
    """

    # Read county IDs and format them as five-digit strings.
    with open(population_json, encoding="utf-8-sig") as f:
        population = json.load(f)

    json_ids = [str(int(row["ID_County"])).zfill(5) for row in population]

    if len(set(json_ids)) != len(json_ids):
        raise ValueError("Duplicate county IDs in the population JSON.")

    if tensor_ids is None:
        ids = json_ids
        print("District axis: order of the population file, in which MEmilio creates the nodes.")
    else:
        ids = [str(int(value)).zfill(5) for value in tensor_ids]
        if len(set(ids)) != len(ids) or set(ids) != set(json_ids):
            raise ValueError("tensor_ids and the JSON must contain the same unique IDs.")

    if len(ids) != n_districts:
        raise ValueError("The number of district IDs does not match the tensor axis.")

    # Read district names and check that all IDs can be matched.
    names = pd.read_csv(names_csv, sep=";", dtype={"AGS": str}, encoding="utf-8-sig")

    if not {"AGS", "Kreis"}.issubset(names.columns):
        raise ValueError("The district names CSV must have AGS and Kreis columns.")

    names["AGS"] = names["AGS"].str.zfill(5)

    if names["AGS"].duplicated().any():
        raise ValueError("The district names CSV contains duplicate AGS values.")

    name_map = names.set_index("AGS")["Kreis"]
    missing = [key for key in ids if key not in name_map.index or pd.isna(name_map[key])]

    if missing:
        raise ValueError(f"No name found for {len(missing)} county IDs: {missing[:5]}")

    # Preserve the order of the district axis.
    return pd.DataFrame({"district_index": np.arange(len(ids)), "AGS": ids,
                         "district": [name_map[key] for key in ids]})


def make_district_table(results, district_labels):
    # Calculate metrics for each district across all samples, days, and features.
    n, h, d, f = results["shape"]

    if len(district_labels) != d:
        raise ValueError("District labels must match the tensor district axis.")

    regional = results["district"]

    # Sum across age groups and compartments.
    sums = {k: v.sum(axis=(1, 2)) for k, v in regional.items()}

    table = district_labels.copy()
    table["MAE"] = sums["absolute"] / (n * h * f)
    table["MSE"] = sums["squared"] / (n * h * f)
    table["MAPE (%)"] = 100 * safe_divide(sums["percentage"], sums["valid"])

    # Percentage of entries included in MAPE for each district.
    table["MAPE included (%)"] = 100 * sums["valid"] / (n * h * f)

    return table


# =============================================================================
# Heatmaps and trajectories of age groups and compartments
# =============================================================================
def plot_matrix(ax, matrix, title, vmax=None, number_format=".2g", fontsize=8, colorbar=True,
                symbols=False):
    """Draw a heatmap [age group, compartment] with the value in every cell.

    number_format: format specification such as ".1f" or a function of the value.
    symbols: label the compartments with the symbols of the thesis instead of their names.
    """
    # Mask invalid values before displaying the heatmap.
    values = np.asarray(matrix, dtype=float)

    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=HEATMAP,
        aspect="auto",
        vmin=0,
        vmax=vmax
    )

    # Label the columns and rows.
    ax.set_xticks(
        range(len(COMPARTMENTS)),
        [compartment_label(name, symbols) for name in COMPARTMENTS]
    )
    ax.set_yticks(range(len(AGE_GROUPS)), AGE_GROUPS)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)

    ax.set_xlabel("Compartment")
    ax.set_ylabel("Age group")
    ax.set_title(title)

    for a in range(len(AGE_GROUPS)):
        for c in range(len(COMPARTMENTS)):
            value = values[a, c]

            # Display finite values and mark invalid values with a dash.
            if not np.isfinite(value):
                label = "–"
            elif callable(number_format):
                label = number_format(value)
            else:
                label = f"{value:{number_format}}"

            ax.text(
                c,
                a,
                label,
                ha="center",
                va="center",
                color="black",
                fontsize=fontsize
            )

    if colorbar:
        ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03).outline.set_visible(False)
    return image


def group_heatmap_specs():
    # Define the columns and titles for the six heatmaps.
    return [(METRIC_COLUMNS[m], m) for m in METRICS] + [
        (f"{m}_contribution (%)", f"{m} contribution (%)")
        for m in METRICS
    ]


def group_matrix(group_table, column):
    """Values of one column of the group table as matrix [age group, compartment]."""
    matrix = group_table.pivot(
        index="age_group",
        columns="compartment",
        values=column
    )

    # Keep the predefined order of age groups and compartments.
    return matrix.reindex(index=AGE_GROUPS, columns=COMPARTMENTS)


def plot_group_heatmap(group_table, column="MAPE (%)", number_format=".1f"):
    """One heatmap in the size of the thesis, by default the MAPE."""
    with plt.rc_context(PRINT_STYLE):
        fig, ax = plt.subplots(figsize=(4.8, 2.7), constrained_layout=True)
        plot_matrix(ax, group_matrix(group_table, column), column,
                    number_format=number_format, fontsize=8, symbols=True)
        plt.show()
    return fig


def plot_six_group_heatmaps(group_table):
    # Create one heatmap for each metric and contribution.
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 9),
        constrained_layout=True
    )

    for ax, (column, label) in zip(axes.flat, group_heatmap_specs()):
        plot_matrix(ax, group_matrix(group_table, column), label)

    plt.show()


def draw_trajectory_pair(ax, truth, prediction, title):
    # Create one x-axis value for each forecast day.
    days = np.arange(1, truth.shape[1] + 1)

    # Check whether all displayed predictions are exactly identical.
    # At least two trajectories are needed for the comparison.
    same_prediction = (
        prediction.shape[0] > 1
        and np.all(prediction == prediction[0])
    )

    for sample_idx in range(truth.shape[0]):
        style = series_style(sample_idx)

        # Plot each test trajectory.
        ax.plot(
            days,
            truth[sample_idx],
            label=f"Test {sample_idx + 1}",
            **style
        )

        # Plot individual predictions if they are not all identical.
        if not same_prediction:
            ax.plot(
                days,
                prediction[sample_idx],
                "--",
                color=style["color"],
                label=f"Prediction {sample_idx + 1}"
            )

    # Plot identical predictions once as a thick dashed line.
    if same_prediction:
        ax.plot(
            days,
            prediction[0],
            "--",
            color=TEAL,
            linewidth=3,
            label="Mean prediction"
        )

    ax.set_title(title)
    ax.set_xlabel("Forecast day")
    ax.set_ylabel("Population")
    ax.grid(True)


def finish_trajectory_figure(fig, axes, title):
    # Flatten the axes array to support different subplot layouts.
    ax_list = np.asarray(axes, dtype=object).reshape(-1)

    # Collect legend entries from all subplots without duplicates.
    legend_entries = {}

    for ax in ax_list:
        handles, labels = ax.get_legend_handles_labels()

        for handle, label in zip(handles, labels):
            if label not in legend_entries:
                legend_entries[label] = handle

    # Create a shared legend for all subplots.
    if legend_entries:
        fig.legend(
            list(legend_entries.values()),
            list(legend_entries.keys()),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=6 if len(legend_entries) <= 6 else 5
        )


    # Leave space for the title and the two rows of the legend.
    fig.tight_layout(rect=(0, 0.6 / fig.get_figheight(), 1, 1))
    plt.show()


def plot_top2_each_heatmap(results, group_table, n_plot=5):
    """Select the top two entries independently in each of the six heatmaps."""

    # Use at most the available number of test samples.
    n_plot = min(n_plot, results["shape"][0])

    selected_rows = []

    for column, label in group_heatmap_specs():
        # Select the two largest entries in the current heatmap.
        top = group_table.dropna(subset=[column]).nlargest(2, column)

        if top.empty:
            print(f"No valid entries for {label}.")
            continue

        fig, axes = plt.subplots(
            1,
            len(top),
            figsize=(8 * len(top), 5),
            squeeze=False
        )

        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            # Find the selected age group and compartment.
            age_idx = AGE_GROUPS.index(row["age_group"])
            comp_idx = COMPARTMENTS.index(row["compartment"])

            # Select trajectories already summed across districts.
            truth = results["age_true"][:n_plot, :, age_idx, comp_idx]
            pred = results["age_pred"][:n_plot, :, age_idx, comp_idx]

            title = (
                f"{label} rank {rank}: "
                f"{compartment_label(row['compartment'])} / {row['age_group']}\n"
                f"Value: {row[column]:.4g}"
            )

            draw_trajectory_pair(axes[0, rank - 1], truth, pred, title)

            # Store the selected group and its metric value.
            selected_rows.append({
                "heatmap": label,
                "rank": rank,
                "age_group": row["age_group"],
                "compartment": row["compartment"],
                "value": row[column]
            })

        finish_trajectory_figure(
            fig,
            axes,
            f"Top groups: {label} – sum across districts"
        )

    return pd.DataFrame(selected_rows)


def plot_top5_contribution_over_time(results, group_table, top_k=5):
    """Plot the daily metric for groups selected by total error contribution."""

    n, horizon, d, _ = results["shape"]
    sample = results["sample"]
    selected = {}

    for metric in METRICS:
        # Select groups with the largest overall contribution.
        column = f"{metric}_contribution (%)"
        top = group_table.dropna(subset=[column]).nlargest(top_k, column)
        selected[metric] = top

        fig, ax = plt.subplots(figsize=(10, 5))

        for series, (_, row) in enumerate(top.iterrows()):
            a = AGE_GROUPS.index(row["age_group"])
            c = COMPARTMENTS.index(row["compartment"])

            # Sum errors across samples for each forecast day.
            # The stored values are already summed across districts.
            sums = sample[SUM_KEYS[metric]][:, :, a, c].sum(axis=0)

            if metric == "MAPE":
                # Average over valid targets for each day.
                counts = sample["valid"][:, :, a, c].sum(axis=0)
                values = 100 * safe_divide(sums, counts)
            else:
                # Average MAE or MSE over samples and districts.
                values = sums / (n * d)

            ax.plot(
                np.arange(1, horizon + 1),
                values,
                label=f"{row['age_group']}, {compartment_label(row['compartment'])}",
                **series_style(series)
            )

        ax.set_title(f"Daily {metric}: top {len(top)} groups by contribution")
        ax.set_xlabel("Forecast day")
        ax.set_ylabel("MAPE (%)" if metric == "MAPE" else metric)
        ax.grid(True)

        if len(top):
            ax.legend()

        fig.tight_layout()
        plt.show()

        display(top)

    return selected


# =============================================================================
# Districts with the largest errors
# =============================================================================
def plot_top10_districts(district_table, top_k=10):
    """Rank each metric over samples, days, ages and compartments."""

    # Store the selected districts separately for each metric.
    selections = {}

    for metric in METRICS:
        column = METRIC_COLUMNS[metric]

        # Select the districts with the highest values for this metric.
        top = district_table.dropna(subset=[column]).nlargest(top_k, column).copy()
        selections[metric] = top

        # Create labels with the district name and AGS code.
        fig, ax = plt.subplots(figsize=(11, max(4, 0.4 * len(top))))
        labels = [f"{row['district']} (AGS {row['AGS']})" for _, row in top.iterrows()]

        # Reverse the order so that the highest value appears at the top.
        ax.barh(labels[::-1], top[column].to_numpy()[::-1],
                color=LIGHT_BLUE, edgecolor=INK, linewidth=0.75)
        ax.set_xlabel(column)
        ax.set_title(f"Top {len(top)} districts by {column}: all ages and compartments")
        ax.grid(axis="x")
        fig.tight_layout()
        plt.show()

        # Display the metric and the percentage of entries included in MAPE.
        display(top[["district_index", "AGS", "district", column, "MAPE included (%)"]])

    return selections


def collect_top_districts(top_districts, top_k=2):
    """Keep the union of the top districts and their metric/rank labels."""

    # Store each selected district only once.
    selected = {}

    for metric, table in top_districts.items():
        # Select the first top_k districts for the current metric.
        for rank, (_, row) in enumerate(table.head(top_k).iterrows(), start=1):
            idx = int(row["district_index"])

            # Create an entry if the district has not been selected yet.
            selected.setdefault(
                idx,
                {"district": row["district"], "AGS": row["AGS"], "ranks": []}
            )

            # Record all metrics and ranks for which the district was selected.
            selected[idx]["ranks"].append(f"{metric} rank {rank}")

    return selected


def plot_selected_district_heatmaps(results, selected):
    # Create one set of heatmaps for each selected district.
    for idx, info in selected.items():
        # Get the age-group and compartment matrix for each metric.
        matrices = district_matrices(results, idx)

        fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True)

        for ax, metric in zip(axes, METRICS):
            plot_matrix(
                ax,
                matrices[metric],
                "MAPE (%)" if metric == "MAPE" else metric
            )

        # Add the district information and its metric rankings.
        title = (
            f"{info['district']} – AGS {info['AGS']} – index {idx}\n"
            + " | ".join(info["ranks"])
        )

        plt.show()


def plot_selected_district_compartments(Y_test, Y_pred_log, selected, n_plot=5):
    """Plot all compartments per district after summing ages on the original scale."""

    # Use at most the available number of test samples.
    n_plot = min(n_plot, Y_test.shape[0])

    for idx, info in selected.items():
        # Create one subplot for each of the eight compartments.
        fig, axes = plt.subplots(2, 4, figsize=(19, 9), sharex=True)

        for c, comp in enumerate(COMPARTMENTS):
            # Find this compartment's feature index in each age group.
            features = [
                a * len(COMPARTMENTS) + c
                for a in range(len(AGE_GROUPS))
            ]

            # Select the first n_plot samples for this district.
            true_log = np.take(Y_test[:n_plot, :, idx, :], features, axis=-1)
            pred_log = np.take(Y_pred_log[:n_plot, :, idx, :], features, axis=-1)

            # Reverse the log1p transformation and sum across age groups.
            truth = np.expm1(true_log).sum(axis=-1)
            prediction = np.expm1(pred_log).sum(axis=-1)

            # Plot the true and predicted trajectories.
            draw_trajectory_pair(axes.flat[c], truth, prediction, compartment_label(comp))

        title = (
            f"{info['district']} – AGS {info['AGS']} – index {idx}\n"
            + " | ".join(info["ranks"])
        )

        finish_trajectory_figure(fig, axes, title)


def plot_worst_district_groups(results, Y_test, Y_pred_log, selected, n_plot=5):
    """Plot the maximum age/compartment cell for each metric and district."""

    # Use at most the available number of samples.
    n_plot = min(n_plot, results["shape"][0])

    # Store the selected age group, compartment, and error value.
    selected_rows = []

    for idx, info in selected.items():
        # Get the error matrices for the current district.
        matrices = district_matrices(results, idx)

        fig, axes = plt.subplots(1, 3, figsize=(19, 5), squeeze=False)

        for col, metric in enumerate(METRICS):
            matrix = matrices[metric]
            ax = axes[0, col]

            # Skip the metric if the matrix contains no finite values.
            if not np.isfinite(matrix).any():
                ax.set_title(f"{metric}: no valid values")
                continue

            # Find the age group and compartment with the largest error.
            a, c = np.unravel_index(np.nanargmax(matrix), matrix.shape)
            feature = a * len(COMPARTMENTS) + c

            # Select the first n_plot trajectories and reverse log1p.
            truth = np.expm1(Y_test[:n_plot, :, idx, feature])
            pred = np.expm1(Y_pred_log[:n_plot, :, idx, feature])

            suffix = "%" if metric == "MAPE" else ""
            title = (
                f"{metric} rank 1: {compartment_label(COMPARTMENTS[c])} / {AGE_GROUPS[a]}\n"
                f"Value: {matrix[a, c]:.4g}{suffix}"
            )

            draw_trajectory_pair(ax, truth, pred, title)

            # Record the selected group and its metric value.
            selected_rows.append({
                "district_index": idx,
                "AGS": info["AGS"],
                "district": info["district"],
                "metric": metric,
                "age_group": AGE_GROUPS[a],
                "compartment": COMPARTMENTS[c],
                "value": matrix[a, c],
            })

        finish_trajectory_figure(
            fig,
            axes,
            f"Largest district errors: {info['district']} – AGS {info['AGS']}"
        )

    return pd.DataFrame(selected_rows)


# =============================================================================
# Trajectories of the first test samples
# =============================================================================
COMPARTMENT_NAMES = [
    "Susceptible", "Exposed", "Infected without symptoms", "Infected with symptoms",
    "Severe", "Critical", "Recovered", "Deceased",
]


def compartment_titles(symbols=False):
    """Titles of the figures per compartment, e.g. "E: Exposed"."""
    return [f"{compartment_label(short, symbols)}: {name}"
            for short, name in zip(COMPARTMENTS, COMPARTMENT_NAMES)]


def plot_compartment_trajectories(Y_test, Y_pred_log, n_plot=5):
    """
    Plot test and predicted trajectories for each compartment.

    If all displayed prediction trajectories are identical, plot the
    common trajectory once and label it as "Mean prediction".

    Parameters
    ----------
    Y_test : np.ndarray
        Log-transformed test targets:
        [n_test, n_horizons, N_D, 48]

    Y_pred_log : np.ndarray
        Log-scale predictions:
        [n_test, n_horizons, N_D, 48]

    n_plot : int
        Number of test trajectories to plot.
    """

    Y_test = np.asarray(Y_test)
    Y_pred_log = np.asarray(Y_pred_log)

    if Y_test.ndim != 4 or Y_pred_log.ndim != 4:
        raise ValueError("Y_test and Y_pred_log must be four-dimensional.")

    if Y_test.shape != Y_pred_log.shape:
        raise ValueError(
            f"Shapes must match: Y_test={Y_test.shape}, "
            f"Y_pred_log={Y_pred_log.shape}."
        )

    if Y_test.shape[-1] != 48:
        raise ValueError(
            "Expected 48 features: 6 age groups × 8 compartments."
        )

    if n_plot < 1:
        raise ValueError("n_plot must be at least 1.")

    n_plot = min(n_plot, Y_test.shape[0])

    if n_plot == 0:
        raise ValueError("The test set does not contain any samples.")

    # Transform the selected trajectories back to the original scale
    Y_test_original = np.expm1(Y_test[:n_plot])
    Y_pred_original = np.expm1(Y_pred_log[:n_plot])

    forecast_days = np.arange(1, Y_test.shape[1] + 1)

    for compartment_idx, compartment_name in enumerate(compartment_titles()):

        # Select the compartment in each of the six age groups
        idx = [compartment_idx + 8 * age for age in range(6)]

        # Sum over districts and age groups
        # Resulting shape: [n_plot, n_horizons]
        true_data = np.take(
            Y_test_original, idx, axis=3
        ).sum(axis=(2, 3))

        pred_data = np.take(
            Y_pred_original, idx, axis=3
        ).sum(axis=(2, 3))

        # Check whether all displayed prediction curves are identical
        same_prediction = (
            n_plot > 1
            and np.all(pred_data == pred_data[0])
        )

        plt.figure(figsize=(10, 6))

        for i in range(n_plot):
            style = series_style(i)

            # Plot the test trajectory
            plt.plot(
                forecast_days,
                true_data[i],
                linestyle="-",
                linewidth=2,
                label=f"Test trajectory {i + 1}",
                **style,
            )

            # Plot individual predictions if they are different
            if not same_prediction:
                plt.plot(
                    forecast_days,
                    pred_data[i],
                    color=style["color"],
                    linestyle="--",
                    linewidth=2,
                    label=f"Prediction {i + 1}",
                )

        # Plot the common prediction once if all predictions are identical
        if same_prediction:
            plt.plot(
                forecast_days,
                pred_data[0],
                color=TEAL,
                linestyle="--",
                linewidth=3,
                label="Mean prediction",
            )

        plt.title(compartment_name)
        plt.xlabel("Forecast day")
        plt.ylabel("Population")
        plt.grid(True)
        plt.legend(ncol=2)
        plt.tight_layout()
        plt.show()


# =============================================================================
# Mean prediction and test-set quantiles
# =============================================================================
def aggregate_secir_trajectories(Y_log, batch_size=25):
    """Sum log1p SECIR values over districts and age groups per sample."""

    Y_log = np.asarray(Y_log)

    if Y_log.ndim != 4 or Y_log.shape[-1] != 48:
        raise ValueError(
            "Expected shape [samples, days, districts, 48]."
        )

    if min(Y_log.shape[:3]) == 0:
        raise ValueError(
            "Samples, days, and districts must be nonempty."
        )

    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(
            "batch_size must be a positive integer."
        )

    n_samples, n_days, _, _ = Y_log.shape

    # Store one aggregated trajectory per sample and compartment
    totals = np.empty(
        (n_samples, n_days, 8),
        dtype=np.float64,
    )

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)

        for compartment in range(8):

            # Each age group contains eight compartments
            log_values = Y_log[
                start:stop,
                :,
                :,
                compartment::8,
            ]

            # Transform back to the original population scale
            with np.errstate(over="raise", invalid="raise"):
                original_values = np.expm1(
                    np.asarray(log_values, dtype=np.float64)
                )

            if not np.isfinite(original_values).all():
                raise ValueError(
                    "The transformed data contain non-finite values."
                )

            # Sum over districts and age groups
            totals[start:stop, :, compartment] = (
                original_values.sum(axis=(2, 3))
            )

    return totals


def plot_mean_prediction_and_test_quantiles(
    Y_test,
    Y_pred_log,
    batch_size=25,
):
    """
    Plot the mean prediction and test-data quartiles
    for all eight compartments.

    Parameters
    ----------
    Y_test : np.ndarray
        Log-transformed test targets:
        [n_test, n_horizons, N_D, 48].

    Y_pred_log : np.ndarray
        Log-transformed predictions:
        [n_test, n_horizons, N_D, 48].

    batch_size : int
        Number of test samples processed at once.
    """

    Y_test = np.asarray(Y_test)
    Y_pred_log = np.asarray(Y_pred_log)

    if Y_test.shape != Y_pred_log.shape:
        raise ValueError(
            "Y_test and Y_pred_log must have the same shape."
        )

    # Aggregate each test sample over districts and age groups
    test_totals = aggregate_secir_trajectories(
        Y_test,
        batch_size,
    )

    prediction_totals = aggregate_secir_trajectories(
        Y_pred_log,
        batch_size,
    )

    # Calculate test quantiles across test samples
    test_q25, test_q75 = np.quantile(
        test_totals,
        [0.25, 0.75],
        axis=0,
    )

    # Calculate the mean prediction across test samples
    mean_prediction = prediction_totals.mean(axis=0)

    forecast_days = np.arange(
        1,
        Y_test.shape[1] + 1,
    )

    titles = compartment_titles()

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(20, 9),
        sharex=True,
    )

    for compartment, ax in enumerate(axes.flat):

        # Mean prediction
        ax.plot(
            forecast_days,
            mean_prediction[:, compartment],
            color=BLUE,
            linewidth=2.2,
            label="Mean prediction",
        )

        # Lower test quantile
        ax.plot(
            forecast_days,
            test_q25[:, compartment],
            color=GREY,
            linestyle="--",
            linewidth=1.3,
            label="25th percentile (test)",
        )

        # Upper test quantile
        ax.plot(
            forecast_days,
            test_q75[:, compartment],
            color=GREY,
            linestyle=":",
            linewidth=1.7,
            label="75th percentile (test)",
        )

        # Shade the area between the test quantiles
        ax.fill_between(
            forecast_days,
            test_q25[:, compartment],
            test_q75[:, compartment],
            color=LIGHT_BLUE,
            linewidth=0,
            label="Middle 50% of test values",
        )

        ax.set_title(titles[compartment])
        ax.set_xlabel("Forecast day")
        ax.set_ylabel("Population")
        ax.grid(True)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
    )


    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    plt.show()

    return {
        "test_trajectories": test_totals,
        "prediction_trajectories": prediction_totals,
        "mean_prediction": mean_prediction,
        "test_q25": test_q25,
        "test_q75": test_q75,
    }


# =============================================================================
# Metrics per forecast day and per sample (same error sums as metrics_overall)
# =============================================================================
def make_day_table(results):
    """Calculate metrics for each forecast day across all samples, districts, and features."""
    n, h, d, f = results["shape"]

    # The sample sums are already summed across districts. Sum across samples, ages, and compartments.
    sums = {k: v.sum(axis=(0, 2, 3)) for k, v in results["sample"].items()}

    return pd.DataFrame({
        "forecast_day": np.arange(1, h + 1),
        "MAE": sums["absolute"] / (n * d * f),
        "MSE": sums["squared"] / (n * d * f),
        "MAPE (%)": 100 * safe_divide(sums["percentage"], sums["valid"]),
        "MAPE included (%)": 100 * sums["valid"] / (n * d * f),
    })


def plot_day_errors(day_tables):
    """Plot the MAPE and the MAE per forecast day in the size of the thesis.

    day_tables: {label: make_day_table(results)}. One model is drawn as a solid line on a
    linear axis. Several models get their fixed line styles from MODEL_STYLES, a legend and
    a logarithmic axis, because their errors differ by more than one order of magnitude.
    """
    several = len(day_tables) > 1

    with plt.rc_context(PRINT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6))

        for ax, column in zip(axes, ("MAPE (%)", "MAE")):
            for label, table in day_tables.items():
                style = MODEL_STYLES.get(label, {"color": BLUE, "linestyle": "-"})
                if not several:
                    style = {"color": style["color"], "linestyle": "-"}
                ax.plot(table["forecast_day"], table[column], linewidth=1.4, label=label, **style)

            ax.set_xlabel("Forecast day")
            ax.set_ylabel(column)
            ax.set_xlim(1, max(table["forecast_day"].max() for table in day_tables.values()))
            if several:
                ax.set_yscale("log")
                low, high = ax.get_ylim()
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5) if high < 100 * low else (1,)))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.yaxis.set_major_formatter(FuncFormatter(short_number))
            else:
                ax.set_ylim(bottom=0)
                ax.set_title(label)
            ax.grid(True)

        rows = 0
        if several:
            handles, labels = axes[0].get_legend_handles_labels()
            rows = -(-len(labels) // 3)
            fig.legend(handles, labels, loc="upper center", ncol=min(3, len(labels)), handlelength=2.6)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.18 * rows / fig.get_figheight()))
        plt.show()
    return fig


def make_sample_table(results, sample_idx, matrix_id_per_sample):
    """Calculate metrics for each test sample across all days, districts, and features.

    sample_idx: indices of the test samples in the dataset (test_idx of the split).
    matrix_id_per_sample: mobility matrix of every sample of the dataset. Samples with the
    same matrix form a group in the paired comparison (utilities/model_comparison.py).
    """
    n, h, d, f = results["shape"]
    sample_idx = np.asarray(sample_idx)
    if sample_idx.shape != (n,):
        raise ValueError("sample_idx must contain one index per evaluated sample.")

    sums = {k: v.sum(axis=(1, 2, 3)) for k, v in results["sample"].items()}

    return pd.DataFrame({
        "sample": sample_idx,
        "matrix_id": np.asarray(matrix_id_per_sample)[sample_idx],
        "MAE": sums["absolute"] / (h * d * f),
        "MSE": sums["squared"] / (h * d * f),
        "MAPE (%)": 100 * safe_divide(sums["percentage"], sums["valid"]),
    })
