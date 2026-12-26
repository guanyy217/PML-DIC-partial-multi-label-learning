"""Figure 2. Plot five CD diagrams; all coordinates are in PDF points."""
from itertools import combinations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from summarize import METRICS, METHODS, OUR, write_table, require


WIDTH, HEIGHT = 516.96, 104
X_FIRST, PER_RANK = 52.5, 6.6
Y_AXIS, Y_ROW, ROW_GAP = 19.5, 39.5, 8.5
BLACK, RED, INK, EDGE = "#000000", "#be0119", "#111111", "#303030"


def groups(ranks, cd):
    """Maximal contiguous intervals whose full rank range is at most CD."""
    order = ranks.sort_values(kind="stable")
    values = order.to_numpy()
    blocks = []
    for i in range(len(order) - 1):
        j = np.searchsorted(values, values[i] + cd, side="right") - 1
        if j > i and (i == 0 or values[j] - values[i - 1] > cd):
            blocks.append(list(order.index[i:j + 1]))
    for a, b in combinations(METHODS, 2):
        drawn = any(a in g and b in g for g in blocks)
        require(drawn == (abs(ranks[a] - ranks[b]) <= cd), f"Bad CD bar: {a}, {b}")
    return blocks


def draw(stats, out):
    cd = float(stats.cd.iloc[0])
    ranks = stats.pivot(index="method", columns="metric", values="rank")
    step = WIDTH / len(METRICS)
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    labels, intervals = [], []
    for j, metric in enumerate(METRICS):
        off = step * j

        def text(x, y, s, sz=6.65, col=INK, ha="left", bold=False):
            t = ax.text(x + off, y, s, ha=ha, va="center", color=col,
                        fontweight="bold" if bold else "normal", fontsize=sz, zorder=5)
            labels.append(t)
            return t

        def line(x, y, width=0.45, color=INK, z=1, **kw):
            ax.plot(np.array(x) + off, y, color=color, lw=width, zorder=z,
                    solid_capstyle="butt", solid_joinstyle="miter", **kw)

        def xpos(v):
            return X_FIRST + (v - 1) * PER_RANK

        if j:
            line([0, 0], [1.5, HEIGHT - 1.5], 0.34, "#989898")
        text(2.2, 4.7, f"({chr(97 + j)}) {metric}", 7.7, bold=True)
        end = 64
        start = end - PER_RANK * cd
        line([start, end], [4.7] * 2, 0.95, BLACK)
        for x in (start, end):
            line([x, x], [2.65, 6.75], 0.95, BLACK)
        text(step - 2.2, 4.7, f"CD = {cd:.3f}", 6.75, BLACK, "right", True)
        line([X_FIRST, xpos(len(METHODS))], [Y_AXIS] * 2, 0.65, BLACK)
        for v in range(1, len(METHODS) + 1):
            x = xpos(v)
            text(x, 12.5, str(v), 6.4, ha="center")
            line([x, x], [16.5, Y_AXIS], 0.52)
        r = ranks[metric].sort_values(kind="stable")
        for i, (method, v) in enumerate(r.items()):
            ours = method == OUR
            color = RED if ours else INK
            x, y = xpos(v), Y_ROW + ROW_GAP * i
            name = text(2.2, y, method, 6.65, color, bold=ours)
            after = name.get_window_extent(fig.canvas.get_renderer()).x1 * 72 / fig.dpi - off
            rank_x = max(49.5, after + 13.9)
            text(rank_x, y, f"{v:.2f}", 6.65, color, ha="right", bold=ours)
            require(rank_x + 2 < x, f"Not enough room for {method}")
            distance = min((abs(v - u) * PER_RANK for u in r if u != v), default=PER_RANK)
            lw = 0.8 if ours else (0.20 if distance < 0.55 else 0.42)
            line([x, x, rank_x + 1.6], [Y_AXIS, y, y], lw, RED if ours else EDGE)
            if ours:
                line([x], [Y_AXIS], 0, RED, 4, marker="D", ms=3.5, mec="white", mew=0.4)
        for i, block in enumerate(groups(r, cd)):
            y = 22.6 + i * 2.75
            x = [xpos(r[name]) for name in (block[0], block[-1])]
            line(x, [y, y], 1.95, "white", 2)
            line(x, [y, y], 1.32, BLACK, 3)
            intervals.append(dict(metric=metric, bar=i + 1, first_rank=r[block[0]],
                                  last_rank=r[block[-1]], methods=" | ".join(block)))
    fig.canvas.draw()
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in labels]
    for i, b in enumerate(boxes):
        require(b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height,
                f"Label outside canvas: {labels[i].get_text()}")
        for k in range(i):
            require(not b.overlaps(boxes[k]), f"Overlapping labels near {labels[i].get_text()}")
    with mpl.rc_context({"pdf.compression": 9}):
        fig.savefig(out / "Nemenyi.pdf", dpi=450, facecolor="white",
                    metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)
    write_table(intervals, out / "cd_bars.csv")
