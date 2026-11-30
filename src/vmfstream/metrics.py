"""Agreement between the memory's nodes and reference labels."""

import numpy as np


def bcubed(labels: np.ndarray, nodes: np.ndarray) -> tuple[float, float, float]:
    """B-cubed precision, recall and F1 of an assignment against reference labels.

    For each item, precision is the share of the items in its node that share its label, and
    recall the share of the items with its label that share its node; both are averaged over
    items (Bagga and Baldwin, 1998; Amigó et al., 2009).

    Args:
        labels: Reference label of each item, ``[n]``.
        nodes: Node of each item, ``[n]``.

    Returns:
        ``(precision, recall, f1)``.
    """
    labels, nodes = np.asarray(labels), np.asarray(nodes)
    _, label_id = np.unique(labels, return_inverse=True)
    _, node_id = np.unique(nodes, return_inverse=True)
    joint = np.zeros((node_id.max() + 1, label_id.max() + 1))
    np.add.at(joint, (node_id, label_id), 1)
    both = joint[node_id, label_id]
    precision = float(np.mean(both / joint.sum(1)[node_id]))
    recall = float(np.mean(both / joint.sum(0)[label_id]))
    return precision, recall, 2 * precision * recall / (precision + recall)


def windowed_bcubed(labels: np.ndarray, nodes: np.ndarray, days: np.ndarray, size: int = 7,
                    begin: int | None = None) -> tuple[float, float, float]:
    """B-cubed scores averaged over sliding windows, the protocol of online story discovery.

    Window ``i`` holds the items of days ``(end - size, end]`` with ``end = begin + i``; a window
    whose last day has no item is skipped, and each window is scored with :func:`bcubed` on the
    nodes the items were given when they arrived. This reproduces the evaluation code of SCStory
    (Yoon et al., 2023), which the paper follows.

    Args:
        labels: Reference label of each item, ``[n]``.
        nodes: Node of each item, ``[n]``.
        days: Integer day of each item, ``[n]``, non-decreasing.
        size: Days per window.
        begin: Last day of the first window; by default the day after the first item's.

    Returns:
        Mean ``(precision, recall, f1)`` over the windows.
    """
    labels, nodes, days = np.asarray(labels), np.asarray(nodes), np.asarray(days)
    begin = int(days[0]) + 1 if begin is None else begin
    scores = []
    for i in range(len(np.unique(days[days >= begin]))):
        end = begin + i
        if not (days == end).any():
            continue
        inside = (days > end - size) & (days <= end)
        scores.append(bcubed(labels[inside], nodes[inside]))
    return tuple(float(x) for x in np.mean(scores, axis=0))
