import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke
from matplotlib.ticker import PercentFormatter

# ---------------- Settings ----------------
RESULTS_FILE = "results.json"
OUTPUT_FILE = "experiment2.svg"
LOGIT_LIMITS = (-1.15, 0.0)  # left graph
WIN_LIMITS = (0, 80)  # right graph, in %
TEXT_ALPHA = 0.6  # opacity of the values written on the bars (1 = solid, 0 = invisible)
FIG_SIZE = (13, 7)

# Font sizes (same as experiment 1)
FS_SUPTITLE = 22
FS_TITLE = 16
FS_AXIS_LABEL = 15
FS_TICKS = 13
FS_LEGEND = 13
FS_VALUES = 15  # numbers written on the bars

STATES = [  # (legend label, tick label, color)
    ("Not tilted (Z = 0)", "Not tilted\n(Z = 0)", "tab:green"),
    ("Tilted (Z = 1)", "Tilted\n(Z = 1)", "tab:red"),
]

# ---------------- Data ----------------
with open(RESULTS_FILE, encoding="utf-8") as f:
    hmm = json.load(f)["experiments"]["tilt"]["variants"]["form HMM"]

player = [hmm["normal"], hmm["tilted"]]
team = [hmm["real_matches_team_win_prob"][k] for k in ("Z = 0", "Z = 1")]

# ---------------- Plot ----------------
x = np.arange(len(STATES))
width = 0.6

fig, (ax_player, ax_team) = plt.subplots(1, 2, figsize=FIG_SIZE)


def draw(axis, results, value_format, label_y):
    for pos, (label, _, color), res in zip(x, STATES, results):
        value, low, high = res["value"], res["low"], res["high"]
        # yerr expects distances from the bar end, not the absolute bounds
        axis.bar(pos, value, width, label=label, color=color,
                 yerr=[[value - low], [high - value]], capsize=5,
                 error_kw={"elinewidth": 1.5, "capthick": 1.5})
        # value written on the bar, next to its base (semi-transparent)
        axis.text(pos, label_y, value_format.format(value), ha="center",
                  va="bottom" if value > 0 else "top",
                  color="white", fontsize=FS_VALUES, fontweight="bold",
                  zorder=5, alpha=TEXT_ALPHA,
                  path_effects=[withStroke(linewidth=3, foreground=color, alpha=TEXT_ALPHA)])


draw(ax_player, player, "{:.2f}", label_y=-0.015)
draw(ax_team, team, "{:.1f}", label_y=1.0)

# ---------------- Style (shared by both graphs) ----------------
for axis, legend_position in ((ax_player, "lower left"), (ax_team, "upper left")):
    axis.set_xticks(x, [tick for _, tick, _ in STATES])
    axis.set_xlim(-0.6, 1.6)
    axis.tick_params(axis="both", labelsize=FS_TICKS)
    axis.legend(title="Error bars : 95% confidence intervals", loc=legend_position, frameon=False,
                fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)
    axis.grid(axis="y", linestyle="--", alpha=0.4)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)

ax_player.set_ylim(*LOGIT_LIMITS)
ax_player.axhline(0, color="black", linewidth=1)
ax_player.set_ylabel("Average player performance value", fontsize=FS_AXIS_LABEL)
ax_player.set_title("Player performance when \n the player is not tilted vs tilted", fontsize=FS_TITLE, pad=12)

ax_team.set_ylim(*WIN_LIMITS)
ax_team.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
ax_team.set_ylabel("Average win probability of the player's team", fontsize=FS_AXIS_LABEL)
ax_team.set_title("Team win probability when\nthe player is not tilted vs tilted", fontsize=FS_TITLE, pad=12)

fig.suptitle("Experiment 2 results", fontsize=FS_SUPTITLE, fontweight="bold")

fig.tight_layout(w_pad=3)
fig.savefig(OUTPUT_FILE, dpi=200, format="svg")
fig.savefig(OUTPUT_FILE.replace(".svg", ".png"), dpi=200)
plt.show()