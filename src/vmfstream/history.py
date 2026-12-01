"""The record of a stream read by a memory, and the analyses built on it.

The memory keeps no items, only the statistics of its nodes. Everything about the past, which
items a node holds, how its mass and centre moved, which nodes a query matches at a date, is
recovered from this record. Because the statistics are sums, they can be recomputed from it:
exactly with hard write, and from each item's share in its own node with soft write.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vmfstream import vmf


@dataclass(frozen=True)
class NodeSummary:
    """One node over the whole stream.

    Attributes:
        node: Identity of the node.
        size: Items assigned to it.
        first: Time of its first item.
        last: Time of its last item.
        ended: Time it left the memory (expiry or eviction), or ``None`` if still active.
    """

    node: int
    size: int
    first: float
    last: float
    ended: float | None


@dataclass(frozen=True)
class PartSummary:
    """One part of a node at a given time, recomputed from the record.

    Attributes:
        part: Identity of the part within its node.
        mass: Forgotten mass of its items at that time.
        centre: Unit centre of its items, forgotten, ``[d]``.
        items: Positions in the stream of its items up to that time, oldest first.
    """

    part: int
    mass: float
    centre: np.ndarray
    items: np.ndarray


class History:
    """What a memory did with a stream, item by item.

    Created by :meth:`vmfstream.Memory.read`; not built by hand.

    Attributes:
        times: Arrival time of each item, ``[n]``.
        node: Node each item went to, ``[n]``.
        born: Whether a node was born for the item, ``[n]``.
        share: Share of the item written to its node, ``[n]`` (1 with hard write).
        points: The items as points on the memory's sphere, ``[n, d]``.
        surprise: ``-log p(item | memory before it)`` of each item, in nats, ``[n]``.
        ended: Time each node left the memory (expiry or eviction), by node.
        candidates: With ``Memory.read(..., candidates=k)``, the ``k`` best options of each
            item's read, best first, ``[n, k]``: a node, ``-1`` for the new-story slot, or ``-2``
            where there were fewer options. ``None`` otherwise.
        advantage: Log-probability of each candidate minus that of the new-story slot, in nats,
            ``[n, k]`` (``0`` for the slot itself).
        posterior: Posterior probability of each candidate, ``[n, k]``.
        part: With ``Memory(parts=C)``, the part of its node each item went to, ``[n]``;
            ``-1`` without parts.
        merges: With parts, the merges of two parts, one row per merge, ``[m, 4]``: the item
            whose writing made it, the node, the part absorbed and the part that kept its identity.
        config: Hyperparameters of the memory that read the stream.
    """

    def __init__(self, config: dict, candidates: int = 0):
        self.config = dict(config)
        self.traced = int(candidates)
        self._trace: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.candidates = self.advantage = self.posterior = None
        self._times: list[float] = []
        self._node: list[int] = []
        self._born: list[bool] = []
        self._share: list[float] = []
        self._points: list[np.ndarray] = []
        self._surprise: list[float] = []
        self._part: list[int] = []
        self._merges: list[tuple[int, int, int, int]] = []
        self.ended: dict[int, float] = {}
        self._frozen = False

    # Called by Memory while reading.
    def _record(self, time, z, step, share, trace=None, part=-1, merge=None) -> None:
        if self._frozen:
            self._thaw()
        if self.traced:
            self._trace.append(trace)
        self._times.append(time)
        self._node.append(step.node)
        self._born.append(step.born)
        self._share.append(share)
        self._points.append(z.astype(np.float32))
        self._surprise.append(step.surprise)
        if merge is not None:
            self._merges.append((len(self._times) - 1, *merge))
        self._part.append(part)

    def _end(self, idents, time) -> None:
        for i in np.atleast_1d(idents).tolist():
            self.ended.setdefault(int(i), float(time))

    def _thaw(self) -> None:
        self._times, self._node, self._born = list(self.times), list(self.node), list(self.born)
        self._share, self._points, self._surprise = list(self.share), list(self.points), list(self.surprise)
        self._part, self._merges = list(self.part), [tuple(m) for m in self.merges.tolist()]
        if self.traced:
            self._trace = list(zip(self.candidates, self.advantage, self.posterior))
        self._frozen = False

    def _finish(self, memory=None) -> None:
        self.times = np.asarray(self._times, dtype=np.float64)
        self.node = np.asarray(self._node, dtype=np.int64)
        self.born = np.asarray(self._born, dtype=bool)
        self.share = np.asarray(self._share, dtype=np.float64)
        self.points = np.stack(self._points) if self._points else np.zeros((0, self.config["dim"]), np.float32)
        self.surprise = np.asarray(self._surprise, dtype=np.float64)
        self.part = np.asarray(self._part, dtype=np.int64)
        self.merges = np.asarray(self._merges, dtype=np.int64).reshape(-1, 4)
        if self.traced:
            k = self.traced
            self.candidates = np.array([c for c, _, _ in self._trace], dtype=np.int64).reshape(-1, k)
            self.advantage = np.array([a for _, a, _ in self._trace], dtype=np.float32).reshape(-1, k)
            self.posterior = np.array([p for _, _, p in self._trace], dtype=np.float32).reshape(-1, k)
        self._frozen = True

    def __len__(self) -> int:
        return len(self.times)

    @property
    def half_life(self) -> float:
        return float(self.config["half_life"])

    # ------------------------------------------------------------------ nodes

    def summary(self, min_size: int = 1) -> list[NodeSummary]:
        """Every node with at least ``min_size`` items, largest first."""
        out = []
        idents, counts = np.unique(self.node, return_counts=True)
        for ident, count in zip(idents.tolist(), counts.tolist()):
            if count < min_size:
                continue
            t = self.times[self.node == ident]
            out.append(NodeSummary(ident, count, float(t[0]), float(t[-1]), self.ended.get(ident)))
        return sorted(out, key=lambda s: -s.size)

    def largest(self, k: int = 8) -> list[int]:
        """Identities of the ``k`` nodes with most items."""
        return [s.node for s in self.summary()[:k]]

    def items(self, node: int, until: float | None = None) -> np.ndarray:
        """Positions in the stream of the items of a node, optionally up to a time."""
        mask = self.node == node
        if until is not None:
            mask &= self.times <= until
        return np.flatnonzero(mask)

    def active(self, time: float, min_mass: float = 0.1) -> dict[int, float]:
        """Nodes whose forgotten mass at ``time`` is at least ``min_mass``, with that mass."""
        seen = self.times <= time
        weight = self.share[seen] * np.exp((self.times[seen] - time) * math.log(2) / self.half_life)
        mass: dict[int, float] = {}
        for ident, w in zip(self.node[seen].tolist(), weight.tolist()):
            mass[ident] = mass.get(ident, 0.0) + w
        return {i: m for i, m in mass.items() if m >= min_mass and not (i in self.ended and self.ended[i] <= time)}

    # ------------------------------------------------------- statistics in time

    def masses(self, nodes: list[int] | None = None, every: float = 24.0) -> tuple[np.ndarray, np.ndarray]:
        """Forgotten mass of nodes on a regular grid of times.

        Args:
            nodes: Nodes to follow; the eight largest by default.
            every: Spacing of the grid, in the stream's time unit.

        Returns:
            ``(grid, mass)`` with ``grid [T]`` and ``mass [len(nodes), T]``. A node's mass is zero
            before its first item and after it left the memory.
        """
        nodes = self.largest() if nodes is None else list(nodes)
        grid = np.arange(self.times[0], self.times[-1] + every, every)
        out = np.zeros((len(nodes), len(grid)))
        rate = math.log(2) / self.half_life
        for row, ident in enumerate(nodes):
            idx = self.items(ident)
            t, w = self.times[idx], self.share[idx]
            for col, g in enumerate(grid):
                seen = t <= g
                if seen.any():
                    out[row, col] = (w[seen] * np.exp((t[seen] - g) * rate)).sum()
            if ident in self.ended:
                out[row, grid >= self.ended[ident]] = 0.0
        return grid, out

    def trajectory(self, node: int, every: float = 24.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The centre of a node on a regular grid of times, from its first item to its last.

        The centre at time ``t`` is the direction of the forgotten sum of the node's items up
        to ``t``, as the memory computes it.

        Returns:
            ``(grid, centre, mass)`` with ``grid [T]``, unit ``centre [T, d]`` and ``mass [T]``.
        """
        idx = self.items(node)
        t, w, z = self.times[idx], self.share[idx], self.points[idx].astype(np.float64)
        end = self.ended.get(node, t[-1])
        grid = np.arange(t[0], min(t[-1], end) + 1e-9, every)
        rate = math.log(2) / self.half_life
        centres, mass = [], []
        for g in grid:
            seen = t <= g
            weight = w[seen] * np.exp((t[seen] - g) * rate)
            s = weight @ z[seen]
            centres.append(s / max(np.linalg.norm(s), 1e-12))
            mass.append(weight.sum())
        return grid, np.array(centres), np.array(mass)

    def statistics(self, node: int, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mass, concentration and centre of a node at the given times, recomputed from the record.

        The memory's own formulas on its own statistics: the forgotten sum and mass of the node's
        items up to each time, and the pseudo-mass it was born with, forgotten since. Exact with
        hard write. With soft write the record keeps only each item's share in its own node, so
        the slivers other items left in this node are missing.

        Returns:
            ``(mass [T], concentration [T], centre [T, d])``; ``nan`` before the node's first item
            and after it left the memory.
        """
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        idx = self.items(node)
        t, w, z = self.times[idx], self.share[idx], self.points[idx].astype(np.float64)
        rate = math.log(2) / self.half_life
        age = times[:, None] - t[None, :]
        weight = np.where(age >= 0, w * np.exp(-np.maximum(age, 0) * rate), 0.0)
        s, mass = weight @ z, weight.sum(1)
        pseudo = self.config["prior_mass"] * np.exp(-np.maximum(times - t[0], 0) * rate)
        length = np.linalg.norm(s, axis=1)
        kappa = np.array(vmf.concentration(length / np.maximum(mass + pseudo, 1e-12), self.config["dim"],
                                           self.config["max_concentration"]), dtype=np.float64)
        centre = s / np.maximum(length, 1e-12)[:, None]
        gone = (times < t[0]) | (times > self.ended.get(node, np.inf))
        mass[gone], kappa[gone], centre[gone] = np.nan, np.nan, np.nan
        return mass, kappa, centre

    def parts(self, node: int, time: float, min_mass: float = 0.0) -> list[PartSummary]:
        """The parts of a node at a time, heaviest first, recomputed from the record (needs ``Memory(parts=C)``).

        Each item of the node up to ``time`` belongs to the part it went to, or to the part that absorbed that one
        in a later merge before ``time``. A part's mass and centre are the forgotten sums of its items, as the
        memory keeps them: exact with hard write; with soft write, the slivers other items left in the node are
        missing, as in :meth:`statistics`.
        """
        if not self.config.get("parts"):
            raise ValueError("this history has no parts: read the stream with Memory(parts=C)")
        idx = self.items(node, time)
        if len(idx) == 0:
            return []
        owner = {}
        for item, ident, absorbed, keeper in self.merges.tolist():
            if ident == node and self.times[item] <= time:
                owner[absorbed] = keeper

        def root(p: int) -> int:
            while p in owner:
                p = owner[p]
            return p

        current = np.array([root(p) for p in self.part[idx].tolist()])
        weight = self.share[idx] * np.exp((self.times[idx] - time) * math.log(2) / self.half_life)
        out = []
        for p in np.unique(current).tolist():
            mine = current == p
            mass = float(weight[mine].sum())
            if mass < min_mass:
                continue
            s = weight[mine] @ self.points[idx[mine]].astype(np.float64)
            out.append(PartSummary(p, mass, s / max(np.linalg.norm(s), 1e-12), idx[mine]))
        return sorted(out, key=lambda q: -q.mass)

    # ---------------------------------------------------------------- retrieve

    def centre(self, node: int, until: float | None = None, half_life: float | None = None) -> np.ndarray:
        """Unit centre of a node's items up to ``until``, weighted by recency with ``half_life``
        (the memory's by default; ``0`` for the plain mean)."""
        idx = self.items(node, until)
        z = self.points[idx].astype(np.float64)
        h = self.half_life if half_life is None else half_life
        weight = np.exp((self.times[idx] - self.times[idx][-1]) * math.log(2) / h) if h > 0 else np.ones(len(idx))
        s = weight @ z
        return s / max(np.linalg.norm(s), 1e-12)

    def exemplars(self, node: int, central: int = 5, diverse: int = 3, until: float | None = None,
                  duplicate: float = 0.95) -> np.ndarray:
        """Items that best represent a node: the most central, then the most diverse.

        Central items are those closest to the recency-weighted centre. Diverse ones are added by
        maximal marginal relevance. An item at cosine ``duplicate`` or more from one already
        chosen (the same wire story under several outlets) is skipped.

        Returns:
            Positions in the stream of the chosen items, central first.
        """
        idx = self.items(node, until)
        z = self.points[idx].astype(np.float64)
        relevance = z @ self.centre(node, until)
        chosen: list[int] = []
        for i in np.argsort(-relevance):
            if len(chosen) == central:
                break
            if not chosen or (z[chosen] @ z[i]).max() < duplicate:
                chosen.append(int(i))
        while len(chosen) < min(central + diverse, len(idx)):
            redundancy = (z @ z[chosen].T).max(1)
            score = 0.5 * relevance - 0.5 * redundancy
            score[chosen] = -np.inf
            score[redundancy >= duplicate] = -np.inf
            if not np.isfinite(score).any():
                break
            chosen.append(int(score.argmax()))
        return idx[chosen]

    def query(self, point: np.ndarray, time: float | None = None, before: float = 168.0, after: float = 720.0,
              min_items: int = 3, k: int = 5) -> list[tuple[int, float]]:
        """Nodes that match a query, by cosine between the query and their centres.

        Args:
            point: The query as a point on the memory's sphere (see :meth:`vmfstream.Memory.project`).
            time: If given, only items from ``time - before`` to ``time + after`` count, and a
                node's centre is the mean of its items in that window.
            before: Window before ``time``.
            after: Window after ``time``.
            min_items: Least items a node needs in the window.
            k: Nodes returned.

        Returns:
            ``(node, cosine)`` pairs, best first.
        """
        q = np.asarray(point, dtype=np.float64)
        q = q / max(np.linalg.norm(q), 1e-12)
        window = np.ones(len(self), dtype=bool) if time is None else (self.times >= time - before) & (self.times <= time + after)
        scores = []
        for ident in np.unique(self.node[window]).tolist():
            mine = window & (self.node == ident)
            if mine.sum() < min_items:
                continue
            c = self.points[mine].astype(np.float64).mean(0)
            scores.append((ident, float(q @ c / max(np.linalg.norm(c), 1e-12))))
        return sorted(scores, key=lambda s: -s[1])[:k]

    # ------------------------------------------------------------ save, load

    def save(self, path: str | Path) -> None:
        """Save to one ``.npz`` file."""
        ended = np.array(sorted(self.ended.items()), dtype=np.float64).reshape(-1, 2)
        trace = dict(candidates=self.candidates, advantage=self.advantage, posterior=self.posterior) if self.traced else {}
        np.savez_compressed(path, config=np.array(repr(self.config)), times=self.times, node=self.node, born=self.born,
                            share=self.share, points=self.points, surprise=self.surprise, ended=ended, part=self.part,
                            merges=self.merges, **trace)

    @classmethod
    def load(cls, path: str | Path) -> "History":
        """Load a history saved with :meth:`save`."""
        import ast

        data = np.load(path)
        history = cls(ast.literal_eval(str(data["config"])))
        for name in ("times", "node", "born", "share", "points", "surprise"):
            setattr(history, name, data[name])
        history.ended = {int(i): float(t) for i, t in data["ended"]}
        history.part = data["part"] if "part" in data else np.full(len(history.times), -1, dtype=np.int64)
        history.merges = data["merges"] if "merges" in data else np.zeros((0, 4), dtype=np.int64)
        if "candidates" in data:
            history.traced = data["candidates"].shape[1]
            history.candidates, history.advantage, history.posterior = data["candidates"], data["advantage"], data["posterior"]
        history._frozen = True
        return history
