"""Shared matplotlib style for static charts (notebooks, reports).

Colors are the first three slots of a validated categorical palette (they
pass colorblind separation as a set) and are fixed per entity, never by rank.
Static images use light mode only.
"""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib as mpl
from matplotlib.axes import Axes

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SLOTS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894")

CATEGORY_COLORS: dict[str, str] = dict(zip(("FOODS", "HOBBIES", "HOUSEHOLD"), SLOTS))
STORE_COLORS: dict[str, str] = dict(zip(("CA_1", "TX_1", "WI_1"), SLOTS))
SINGLE_SERIES = SLOTS[0]


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 22,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "lines.linewidth": 2.0,
            "lines.markersize": 8,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_PRIMARY,
            "figure.dpi": 110,
        }
    )


def label_line_ends(ax: Axes, labels: Iterable[str], min_gap_frac: float = 0.04) -> None:
    """Write each line's label just past its last point, nudging apart overlaps."""
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    ymin, ymax = ax.get_ylim()
    gap = (ymax - ymin) * min_gap_frac
    ends = []
    for name in labels:
        ln = lines.get(name)
        if ln is None or len(ln.get_xdata()) == 0:
            continue
        ends.append([name, ln.get_xdata()[-1], float(ln.get_ydata()[-1])])
    ends.sort(key=lambda e: e[2])
    for prev, cur in zip(ends, ends[1:]):
        if cur[2] - prev[2] < gap:
            cur[2] = prev[2] + gap
    for name, x, y in ends:
        ax.annotate(
            name, (x, y), xytext=(6, 0), textcoords="offset points",
            va="center", ha="left", color=TEXT_PRIMARY, fontsize=9,
        )


def legend_above(ax: Axes, ncols: int) -> None:
    """Legend in one row above the plot, right-aligned, clear of the data."""
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=ncols, handlelength=1.5, borderaxespad=0.2)


def reference_line(ax: Axes, y: float = 1.0) -> None:
    ax.axhline(y, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
