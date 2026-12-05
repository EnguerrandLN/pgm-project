import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke
from matplotlib.ticker import PercentFormatter

# ---------------- Settings ----------------
RESULTS_FILE = "results.json"
OUTPUT_FILE = "accuracy_experiment1.svg"
Y_LIMITS = (0.52, 0.58)  # zoomed axis of the top graph
GAIN_LIMITS = (-0.5, 3.45)  # bottom graph, in percentage points
TEXT_ALPHA = 0.6  # opacity of the values written on the bars (1 = solid, 0 = invisible)
FIG_SIZE = (11, 10)  # smaller figure = less shrinking in the report = bigger-looking text
SHOW_PLUS = False  # True: "+0.82", False: "0.82" (shorter, avoids labels touching)

# Font sizes (increase these if you still want bigger text)
FS_SUPTITLE = 22
FS_TITLE = 16
FS_AXIS_LABEL = 15
FS_TICKS = 13
FS_LEGEND = 13
FS_VALUES = 11  # numbers written on the bars, top graph
FS_VALUES_GAIN = 10  # numbers written on the bars, bottom graph (labels are longer)

MODELS = {  # key in the JSON: (legend label, color)
    "logistic": ("Logistic regression", "tab:blue"),
    "random forest": ("Random forest classifier", "tab:orange"),
}

# ---------------- Data ----------------
with open(RESULTS_FILE, encoding="utf-8") as f:
    rows = json.load(f)["experiments"]["accuracy"]["rows"]

# 8 categories, in the order of the file
categories = list(dict.fromkeys(row["network"] for row in rows))
table = {(row["network"], row["y_function"]): row for row in rows}

# ---------------- Plot ----------------
x = np.arange(len(categories))
width = 0.4

fig, (ax, ax_gain) = plt.subplots(2, 1, figsize=FIG_SIZE)

gain_format = "{:+.2f}" if SHOW_PLUS else "{:.2f}"

for i, (model, (label, color)) in enumerate(MODELS.items()):
    positions = x + (i - 0.5) * width
    bar_style = dict(label=label, color=color, capsize=5,
                     error_kw={"elinewidth": 1.5, "capthick": 1.5})

    # --- top graph: accuracy ---
    acc = np.array([table[c, model]["accuracy"] for c in categories])
    low = np.array([table[c, model]["low"] for c in categories])
    high = np.array([table[c, model]["high"] for c in categories])

    # yerr expects distances from the bar top, not the absolute bounds
    ax.bar(positions, acc, width, yerr=[acc - low, high - acc], **bar_style)

    # value written inside each bar (semi-transparent)
    for pos, a in zip(positions, acc):
        ax.text(pos, Y_LIMITS[0] + 0.001, f"{a * 100:.1f}", ha="center", va="bottom",
                color="white", fontsize=FS_VALUES, fontweight="bold", alpha=TEXT_ALPHA)

    # --- bottom graph: difference with the draft baseline (percentage points) ---
    gain = 100 * np.array([table[c, model]["gain_vs_draft"] for c in categories])
    gain_low = 100 * np.array([table[c, model]["gain_low"] for c in categories])
    gain_high = 100 * np.array([table[c, model]["gain_high"] for c in categories])

    ax_gain.bar(positions, gain, width, yerr=[gain - gain_low, gain_high - gain], **bar_style)

    # value written at the very bottom of each bar, like in the top graph (semi-transparent)
    for pos, g in zip(positions, gain):
        ax_gain.text(pos, 0.03, gain_format.format(g) if g else "0", ha="center", va="bottom",
                     color="white" if g else color, fontsize=FS_VALUES_GAIN, fontweight="bold",
                     zorder=5, alpha=TEXT_ALPHA,
                     # thin outline in the bar color keeps the number readable over the error bar
                     path_effects=[withStroke(linewidth=3, foreground=color if g else "white",
                                              alpha=TEXT_ALPHA)])

# ---------------- Style (shared by both graphs) ----------------
tick_labels = [
    " +\n".join(part.capitalize() if k == 0 else part
                for k, part in enumerate(c.split(" + ")))
    for c in categories
]

for axis in (ax, ax_gain):
    axis.set_xticks(x, tick_labels)
    axis.tick_params(axis="both", labelsize=FS_TICKS)
    axis.set_xlabel("Bayesian Network structures", fontsize=FS_AXIS_LABEL)
    axis.legend(title="Error bars: 95% confidence intervals", loc="upper left", frameon=False,
                fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)
    axis.grid(axis="y", linestyle="--", alpha=0.4)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)

ax.set_ylim(*Y_LIMITS)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
ax.set_ylabel("Average Accuracy", fontsize=FS_AXIS_LABEL)
ax.set_title("Accuracy for the Bayesian Network structures\n with Logistic Regression and Random Forest Classifier for game outcome prediction.",
             fontsize=FS_TITLE, pad=12)

ax_gain.set_ylim(*GAIN_LIMITS)
ax_gain.axhline(0, color="black", linewidth=1)  # draft baseline
ax_gain.set_ylabel("Accuracy gain over Draft (percentage)", fontsize=FS_AXIS_LABEL)
ax_gain.set_title("Accuracy difference with the Draft-only baseline", fontsize=FS_TITLE, pad=12)

fig.suptitle("Experiment 1 results", x=0.525, fontsize=FS_SUPTITLE, fontweight="bold")

fig.tight_layout(h_pad=3)
fig.savefig(OUTPUT_FILE, dpi=200, format="svg")
plt.show()