"""The mass of the largest nodes over time, as bands."""

from typing import TYPE_CHECKING

from vmfstream.history import History

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

PALETTE = ["#2F6F9F", "#D08C2E", "#3B7D4F", "#6B4C9A", "#B5523B", "#2E9AA6", "#A68A5B", "#C2649A",
           "#6E8B2E", "#4E5FB0", "#8E5B2E", "#5F7A96"]


def timeline(history: History, nodes: list[int] | None = None, top: int = 8, every: float = 24.0,
             labels: dict[int, str] | None = None, time_unit: float = 24.0, ax: "Axes | None" = None) -> "Figure":
    """Bands of forgotten mass of the largest nodes, one row per node.

    Each band grows while its node receives items and thins once they stop, at the memory's
    half-life.

    Args:
        history: The history of a stream.
        nodes: Nodes to draw; the ``top`` largest by default.
        top: How many nodes, if ``nodes`` is not given.
        every: Spacing of the time grid, in the stream's unit.
        labels: Text for each node; its identity by default.
        time_unit: Stream units per unit on the horizontal axis (24: hours shown as days).
        ax: A matplotlib axes; a new figure if ``None``.

    Returns:
        The matplotlib figure.
    """
    import matplotlib.pyplot as plt

    nodes = history.largest(top) if nodes is None else list(nodes)
    grid, mass = history.masses(nodes, every)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.45 * len(nodes) + 1.0))
    x = (grid - grid[0]) / time_unit
    scale = 0.45 / max(mass.max(), 1e-12)
    for row, ident in enumerate(nodes):
        y = len(nodes) - 1 - row
        half = mass[row] * scale
        colour = PALETTE[row % len(PALETTE)]
        ax.fill_between(x, y - half, y + half, color=colour, linewidth=0)
        ax.text(x[0] - 0.01 * (x[-1] - x[0]), y, (labels or {}).get(ident, f"node {ident}"),
                ha="right", va="center", fontsize=9)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(nodes) - 0.4)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("days" if time_unit == 24.0 else "time")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    return ax.figure
