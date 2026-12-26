"""Figure 3. Plot the 2 x 3 panels from profiles computed in summarize.py."""
import matplotlib.pyplot as plt
import numpy as np

from summarize import KEYS, PARAMETERS, require


SERIES = [
    ("Bibtex", "xkcd:royal blue", "o", "-"),
    ("RCV1", "xkcd:scarlet", "s", "--"),
    ("Enron", "xkcd:emerald green", "^", "-."),
]
TITLES = ["Bandwidth (log 2)", "Penalty (log 2)", "Exponent"]
XTICKS = [[-4, -2, 0, 2, 4], [-6, -3, 0, 3, 6], [-1, -0.5, 0, 0.5, 1]]
LABELS = [["-4", "-2", "0", "2", "4"], ["-6", "-3", "0", "3", "6"],
          ["-1", "-.5", "0", ".5", "1"]]
XLIM = [(-4.22, 4.22), (-6.4, 6.4), (-1.07, 1.07)]
ROWS = ["100", "200"]


def draw(profiles, out):
    fig, axes = plt.subplots(2, 3, figsize=(250 / 72, 148 / 72))
    fig.subplots_adjust(left=0.144, right=0.987, top=0.79, bottom=0.12,
                        wspace=0.38, hspace=0.38)
    for i, group in enumerate(ROWS):
        for k, key in enumerate(KEYS):
            rows = profiles[(profiles.group == group) & (profiles.dataset == key)]
            _, c, marker, style = SERIES[k]
            for j, parameter in enumerate(PARAMETERS):
                points = rows[rows.parameter == parameter].sort_values("x")
                require(len(points) == [5, 7, 9][j], f"Bad series {key} {parameter}")
                axes[i, j].plot(points.x, points.y, color=c, marker=marker, ls=style,
                                ms=2.95, mew=0.45, mec=c, lw=1.08, clip_on=False)
    for j, parameter in enumerate(PARAMETERS):
        step = 2 if j == 2 else 10
        lo = np.floor(profiles.loc[profiles.parameter == parameter, "y"].min() / step) * step
        for i, group in enumerate(ROWS):
            ax = axes[i, j]
            ax.set_yticks(np.linspace(lo, 100, 3))
            ax.set_ylim(lo - (100 - lo) * 0.06, 100 + (100 - lo) * 0.09)
            ax.set_xticks(XTICKS[j])
            ax.set_xticklabels(LABELS[j])
            ax.set_xlim(XLIM[j])
            ax.grid(axis="y", lw=0.35, c="0.75")
            ax.spines[["top", "right"]].set_visible(False)
            for n in ("left", "bottom"):
                ax.spines[n].set_linewidth(0.5)
            ax.tick_params(direction="out", length=1.7, width=0.45, pad=1.2, labelsize=6.8)
            if i == 0:
                ax.set_title(TITLES[j], fontweight="bold", fontsize=7.4, pad=2)
            if j == 0:
                ax.set_ylabel(f"{group}% noise", fontweight="bold", fontsize=7.35, labelpad=2.4)
    fig.legend(axes[0, 0].lines, [s[0] for s in SERIES], loc="upper center",
               bbox_to_anchor=(0.535, 1.016), borderaxespad=0.3, ncol=3, frameon=False,
               fontsize=7.7, columnspacing=2, handlelength=1.85, handletextpad=0.5)
    fig.savefig(out / "parameters.pdf", metadata={"Creator": None, "CreationDate": None})
    plt.close(fig)
