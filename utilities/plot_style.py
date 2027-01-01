"""Colours and plot style of the thesis, shared by all notebooks.

The colours are the ones of the diagrams in the thesis:
    light fills, ink and frames    SECIR diagram and diagrams of the architectures (chapters 2 to 4)
    line colours                   comparison of the five architectures (chapter 5)

Every notebook calls use_thesis_style() once after its imports. To change a colour in all
figures, change it here.
"""

import logging
import os

import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# Otherwise fontTools prints a warning about the date of the math fonts for every saved PDF
logging.getLogger("fontTools").setLevel(logging.ERROR)

# ---------------- Colours of the diagrams (chapters 2 to 4) ----------------
INK = "#273746"           # text, outlines and the simulation
FRAME = "#7D8790"         # dashed frames of the diagrams
LIGHT_GREY = "#E8E8E8"
LIGHT_BLUE = "#DCEAF7"
LIGHT_TEAL = "#D5F0F1"
LIGHT_GREEN = "#DDEEDB"
LIGHT_VIOLET = "#E9DFF2"

# ---------------- Line colours (chapter 5) ----------------
BLUE = "#2C7AC1"
GREEN = "#46843F"
VIOLET = "#9260BE"
TEAL = "#2C8285"
GREY = "#767676"          # also used for reference lines

# Series without a fixed meaning, e.g. single test samples. The markers keep the
# series apart in greyscale and for colour-blind readers.
LINE_COLORS = [BLUE, GREEN, VIOLET, INK, GREY]
MARKERS = ["o", "s", "^", "D", "v"]

# Same colour and line style for a model in every figure
MODEL_STYLES = {
    # baselines without training (mem_sim_final.ipynb)
    "Naive baseline": {"color": INK, "linestyle": (0, (1, 1))},
    "Arithmetic training mean": {"color": GREY, "linestyle": (0, (5, 2))},
    "Last input day": {"color": VIOLET, "linestyle": "-"},
    "Mean of the input days": {"color": TEAL, "linestyle": "-."},
    # trained models
    "GCN": {"color": GREY, "linestyle": ":"},
    "ARMAConv": {"color": TEAL, "linestyle": "-."},
    "Graph WaveNet": {"color": GREEN, "linestyle": "--"},
    "STAEformer": {"color": VIOLET, "linestyle": (0, (7, 3))},
    "Mod. STAEformer": {"color": BLUE, "linestyle": "-"},
}

# Compartments in the order of the dataset, with the fills of the SECIR diagram.
# The figures in the size of the thesis print the symbols. The other figures of the evaluation
# print the names, e.g. I_NS. With THESIS_SYMBOLS = True, they print the symbols as well.
THESIS_SYMBOLS = True
COMPARTMENT_SYMBOLS = {
    "S": r"$S$", "E": r"$E$", "I_NS": r"$I_{\mathrm{NS}}$", "I_Sy": r"$I_{\mathrm{Sy}}$",
    "I_Sev": r"$I_{\mathrm{Sev}}$", "I_Cr": r"$I_{\mathrm{Cr}}$", "R": r"$R$", "D": r"$D$",
}
COMPARTMENT_FILLS = [LIGHT_GREY, LIGHT_TEAL, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE, LIGHT_BLUE,
                     LIGHT_GREEN, LIGHT_GREY]
# Age groups 0-4, 5-14, 15-34, 35-59, 60-79, 80+
AGE_FILLS = [LIGHT_BLUE, LIGHT_GREEN, LIGHT_VIOLET, LIGHT_TEAL, LIGHT_GREY, FRAME]

# Maps and the heat map of the mobility matrix: light blue -> blue -> ink
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "thesis", [(0.0, "#F1F6FB"), (0.08, LIGHT_BLUE), (0.62, BLUE), (1.0, INK)]
)
if SEQUENTIAL.name not in mpl.colormaps:
    mpl.colormaps.register(SEQUENTIAL)

# Heat maps of the errors with black numbers: light blue -> blue, so that the numbers stay readable
# (contrast of black on BLUE: 4.7). For the scale from yellow to red: HEATMAP = mpl.colormaps["YlOrRd"]
HEATMAP = LinearSegmentedColormap.from_list(
    "thesis_heatmap", [(0.0, "#F1F6FB"), (0.12, LIGHT_BLUE), (1.0, BLUE)]
)

TEXT_WIDTH = 6.3          # text width of the thesis in inches

THESIS_STYLE = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "cm",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.prop_cycle": cycler(color=LINE_COLORS),
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": LIGHT_GREY,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "image.cmap": SEQUENTIAL.name,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
}

# Figures in the final size of the thesis (width TEXT_WIDTH, printed without scaling)
PRINT_STYLE = {
    **THESIS_STYLE,
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.titlelocation": "left",
}


def use_thesis_style():
    """Apply the style to all following figures of the notebook."""
    mpl.rcParams.update(THESIS_STYLE)


def save_figure(fig, directory, name):
    """Save a figure as PDF (vector graphic for the thesis) and as PNG."""
    os.makedirs(directory, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(os.path.join(directory, f"{name}.{extension}"), bbox_inches="tight")


def short_number(value, _=None):
    """Tick label with the units k and M, e.g. 250, 40k or 2.5M."""
    for limit, unit in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= limit:
            return f"{value / limit:.3g}{unit}"
    return f"{value:.3g}"


def compartment_label(name, symbols=False):
    """Label of a compartment in a figure: its symbol or its name, see THESIS_SYMBOLS."""
    return COMPARTMENT_SYMBOLS[name] if symbols or THESIS_SYMBOLS else name


def series_style(index):
    """Colour and marker of the series with this index (0, 1, 2, ...)."""
    return {"color": LINE_COLORS[index % len(LINE_COLORS)], "marker": MARKERS[index % len(MARKERS)],
            "markersize": 4.5, "markevery": (3 * (index % 5), 15)}
