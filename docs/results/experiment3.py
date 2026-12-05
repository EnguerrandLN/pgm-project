import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
with open(path) as f:
    res = json.load(f)

exp = res["experiments"]["mastery"]
FUNCTION = "linear"
fn = exp["functions"][FUNCTION]

x = np.array(exp["grid"])  # 0,1,2,3,4,5,7,10,15,20,30,50,75,100,150,200
win = np.array(fn["win_prob"]) * 100  # shape (5, 16): row k -> k+1 players varied
low = np.array(fn["low"]) * 100
high = np.array(fn["high"]) * 100
red_games = int(exp["red_team_games"])

colors = [f"C{k}" for k in (4, 5, 6, 7, 9)]  # purple, brown, pink, gray, cyan
labels = [f"{k} player" + ("s" if k > 1 else "") for k in range(1, 6)]

FIG_SIZE = (11, 5.5)
FS_SUPTITLE = 22
FS_TITLE = 16
FS_AXIS_LABEL = 15
FS_TICKS = 13
FS_LEGEND = 13

fig, ax = plt.subplots(figsize=FIG_SIZE)

# Plot against the real x values on a classical linear axis
for k in range(5):
    ax.plot(x, win[k], color=colors[k], lw=2.2, marker="o", ms=4, label=labels[k])
    ax.fill_between(x, low[k], high[k], color=colors[k], alpha=0.15, lw=0)

# ax.axhline(50, color="grey", ls="--", lw=1, alpha=0.7)

ax.set_xlim(-5, x[-1] + 5)
ax.set_xticks(np.arange(0, x[-1] + 1, 25))  # 0, 25, 50, ..., 200 (all 16 labels would overlap)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))  # values are already 0-100

ax.set_xlabel("Number of games with the champion", fontsize=FS_AXIS_LABEL)
ax.set_ylabel("Average team win probability", fontsize=FS_AXIS_LABEL)
ax.tick_params(axis="both", labelsize=FS_TICKS)
ax.grid(alpha=0.3)
ax.legend(
    title="Shaded area: 95% \n confidence intervals",
    loc="lower right",
    frameon=True,
    fontsize=FS_LEGEND,
    title_fontsize=FS_LEGEND,
)

fig.suptitle("Experiment 3 results", fontweight="bold", fontsize=FS_SUPTITLE)
ax.set_title(
    "Average win probability for a team depending on the number of players\n"
    "with the corresponding number of games with their champion.",
    fontsize=FS_TITLE,
    pad=12,
)

fig.tight_layout(h_pad=3)
fig.savefig("experiment3_mastery_linear.svg", dpi=200, format="svg")
plt.show()