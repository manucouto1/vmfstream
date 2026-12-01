"""The memory: a table of von Mises-Fisher nodes updated by adding and forgetting statistics."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vmfstream import vmf
from vmfstream.history import History
from vmfstream.projection import Projection


@dataclass(frozen=True)
class Step:
    """What happened to one item.

    Attributes:
        node: Identity of the node the item went to (its birth order in the stream).
        born: Whether a node was born for the item.
        probability: Posterior probability of that node (or of a new story, if one was born).
        new_story: Posterior probability of the new-story slot.
        surprise: ``-log p(item | memory before it)``, in nats.
    """

    node: int
    born: bool
    probability: float
    new_story: float
    surprise: float


@dataclass(frozen=True)
class Nodes:
    """The active nodes, one entry per node, in table order.

    Attributes:
        ident: Identity of each node (birth order in the stream).
        mass: Forgotten mass ``N``, as of the last item read.
        concentration: Concentration ``kappa``.
        centre: Unit centre ``mu``, ``[n, d]``.
        born_at: Time at which the node was born.
    """

    ident: np.ndarray
    mass: np.ndarray
    concentration: np.ndarray
    centre: np.ndarray
    born_at: np.ndarray

    def __len__(self) -> int:
        return len(self.ident)


@dataclass(frozen=True)
class Part:
    """One part of a node (see the ``parts`` option of :class:`Memory`).

    Attributes:
        part: Identity of the part within its node (its opening order in the node).
        mass: Forgotten mass, as of the last item read.
        centre: Unit centre, ``[d]``.
    """

    part: int
    mass: float
    centre: np.ndarray


class Memory:
    """An online memory that assigns each item of a stream to a node on arrival.

    Each node keeps three additive statistics: the forgotten sum ``S`` of the points written to
    it, its forgotten mass ``N`` and a pseudo-mass ``n`` without direction. They define a von
    Mises-Fisher density with centre ``S / |S|`` and a concentration estimated from
    ``|S| / (N + n)``. An item is read against every node and a uniform new-story slot under a
    Chinese-restaurant prior over the masses; it goes to the most probable slot, opening a node
    if that slot is the new story. Nothing is trained.

    Args:
        alpha: Mass of the new-story slot in the prior. Higher opens more nodes.
        prior_mass: Pseudo-mass ``n0`` a node is born with. Keeps young nodes from being too narrow.
        half_life: Half-life of every statistic, in the time unit of the stream (hours by default).
        max_concentration: Cap on a node's concentration: how narrow a node can become.
        max_nodes: Rows of the table. When it is full, a new node takes the row of the node
            with least mass.
        dim: Dimension of the sphere, the number of principal directions of the projection.
        expiry: A node whose forgotten mass falls below this leaves the memory before the next
            read. ``0`` turns expiry off.
        hard_write: Write each item whole to its node, instead of spreading it by the posterior.
        parts: Keep, inside each node, up to this many parts: forgotten sums over groups of its
            items, so that a node can be zoomed into. Each item enters its node as a part of its
            own; over budget, the two parts whose merge loses least resultant length become one,
            so a node is always the exact sum of its parts. Parts are never read: assignments are
            the same with any value. ``0`` keeps none.

    Example:
        >>> memory = Memory(half_life=48, max_concentration=350, expiry=0.1, hard_write=True)
        >>> memory.fit_projection(reference_embeddings)
        >>> history = memory.read(embeddings, hours)
    """

    def __init__(
        self,
        alpha: float = 0.01,
        prior_mass: float = 1.0,
        half_life: float = 48.0,
        max_concentration: float = 500.0,
        max_nodes: int = 256,
        dim: int = 256,
        expiry: float = 0.0,
        hard_write: bool = False,
        parts: int = 0,
    ):
        self.alpha = alpha
        self.prior_mass = prior_mass
        self.half_life = half_life
        self.max_concentration = max_concentration
        self.max_nodes = max_nodes
        self.dim = dim
        self.expiry = expiry
        self.hard_write = hard_write
        if parts < 0:
            raise ValueError("parts must be 0 (none) or a positive budget")
        self.parts = int(parts)
        self.projection = Projection(dim)
        self._log_decay = math.log(0.5) / half_life
        self._log_uniform = vmf.log_uniform(dim)
        self.reset()

    # ----------------------------------------------------------------- setup

    @classmethod
    def main(cls, **overrides) -> "Memory":
        """The main configuration of the paper: expiry 0.1, hard write and a cap of 350."""
        options = dict(max_concentration=350.0, expiry=0.1, hard_write=True) | overrides
        return cls(**options)

    def config(self) -> dict:
        """The hyperparameters, as keyword arguments of the constructor."""
        return dict(alpha=self.alpha, prior_mass=self.prior_mass, half_life=self.half_life,
                    max_concentration=self.max_concentration, max_nodes=self.max_nodes, dim=self.dim,
                    expiry=self.expiry, hard_write=self.hard_write, parts=self.parts)

    def fit_projection(self, embeddings: np.ndarray) -> "Memory":
        """Fit the projection on a reference sample ``[n, D]`` that is not the stream to be read."""
        self.projection.fit(embeddings)
        return self

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        """Embeddings ``[n, D]`` (or ``[D]``) as points on the memory's sphere."""
        return self.projection.transform(embeddings)

    def reset(self) -> None:
        """Empty the memory, keeping the projection."""
        K, d = self.max_nodes, self.dim
        self.S = np.zeros((K, d))
        self.N = np.zeros(K)
        self.n = np.zeros(K)
        self.active = np.zeros(K, dtype=bool)
        self.ident = np.full(K, -1, dtype=np.int64)
        self.born_at = np.zeros(K)
        self.births = 0
        C = max(self.parts, 1)
        self.part_S = np.zeros((K, C, d)) if self.parts else np.zeros((K, 0, d))
        self.part_N = np.zeros((K, C)) if self.parts else np.zeros((K, 0))
        self.part_ident = np.full((K, C) if self.parts else (K, 0), -1, dtype=np.int64)
        self.part_births = np.zeros(K, dtype=np.int64)
        self.clock: float | None = None
        self._history: History | None = None

    # ------------------------------------------------------------------ read

    def _density(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        length = np.linalg.norm(self.S, axis=1)
        centre = self.S / np.maximum(length, 1e-12)[:, None]
        kappa = vmf.concentration(length / np.maximum(self.N + self.n, 1e-12), self.dim, self.max_concentration)
        return centre, kappa, vmf.log_normalizer(kappa, self.dim)

    def step(self, embedding: np.ndarray, time: float, *, projected: bool = False) -> Step:
        """Read one item, write it, and return where it went.

        Args:
            embedding: Sentence embedding ``[D]``, or a point ``[d]`` with ``projected=True``.
            time: Arrival time, not earlier than the previous item's.
            projected: ``embedding`` is already a unit point on the memory's sphere.
        """
        z = np.asarray(embedding, dtype=np.float64) if projected else self.project(embedding)
        time = float(time)
        dt = 0.0 if self.clock is None else time - self.clock
        if dt < 0:
            raise ValueError(f"items must arrive in time order: {time} is before {self.clock}")
        decay = math.exp(dt * self._log_decay)

        if self.expiry > 0:  # a dormant node can still win the read: its density outweighs its prior
            gone = self.active & (self.N * decay < self.expiry)
            if gone.any():
                self.active &= ~gone
                if self._history is not None:
                    self._history._end(self.ident[gone], time)

        # Read: posterior over the new-story slot and the active nodes.
        centre, kappa, log_norm = self._density()
        log_density = np.where(self.active, kappa * (centre @ z) + log_norm, -np.inf)
        with np.errstate(divide="ignore"):
            log_prior = np.concatenate([[math.log(self.alpha)], np.where(self.active, np.log(self.N) + dt * self._log_decay, -np.inf)])
        log_prior -= np.logaddexp.reduce(log_prior)
        logits = np.concatenate([[self._log_uniform], log_density]) + log_prior
        top = logits.max()
        total = top + math.log(np.exp(logits - top).sum())
        posterior = np.exp(logits - total)
        trace = None
        if self._history is not None and self._history.traced:
            options = np.argsort(-logits, kind="stable")[: self._history.traced]
            idents = np.where(options == 0, -1, self.ident[np.maximum(options - 1, 0)])
            trace = (np.where(np.isfinite(logits[options]), idents, -2), logits[options] - logits[0], posterior[options])

        written = posterior
        if self.hard_write:
            written = np.zeros_like(posterior)
            written[posterior.argmax()] = 1.0

        # Write: forget everything by the time elapsed, then add the item.
        weights = written[1:]
        self.S *= decay
        self.N *= decay
        self.n *= decay
        part, merge = -1, None
        if self.parts:
            self.part_S *= decay
            self.part_N *= decay
            part, merge = self._write_parts(z, weights)
        self.N += weights
        self.S += weights[:, None] * z

        # Birth: the new-story slot took the largest share.
        born = bool(written[0] > weights.max())
        if born:
            free = ~self.active
            row = int(free.argmax()) if free.any() else int(np.where(self.active, self.N, np.inf).argmin())
            if self.active[row] and self._history is not None:
                self._history._end(self.ident[row : row + 1], time)
            share = written[0]
            self.S[row] = share * z
            self.N[row] = share
            self.n[row] = self.prior_mass
            self.born_at[row] = time
            self.active[row] = True
            self.ident[row] = self.births
            self.births += 1
            if self.parts:
                self.part_S[row] = 0.0
                self.part_N[row] = 0.0
                self.part_ident[row] = -1
                self.part_S[row, 0] = share * z
                self.part_N[row, 0] = share
                self.part_ident[row, 0] = 0
                self.part_births[row] = 1
                part = 0
        else:
            row = int(posterior[1:].argmax())
        self.clock = time

        node = int(self.ident[row])
        step = Step(node=node, born=born, probability=float(posterior[0] if born else posterior[1 + row]),
                    new_story=float(posterior[0]), surprise=float(-total))
        if self._history is not None:
            self._history._record(time, z, step, float(written[0] if born else weights[row]), trace, part, merge)
        return step

    def _write_parts(self, z: np.ndarray, weights: np.ndarray) -> tuple[int, tuple[int, int, int] | None]:
        """Write the item into the parts of every node that takes a share of it; the memory has already forgotten.

        In each node the item is one more part. The node that takes most of it (the item's own node) opens a row for
        it if one is free; when its parts are full, the two whose merge loses least resultant length,
        ``|S_a| + |S_b| - |S_a + S_b|``, become one: usually the item and the part closest to it, but when two older
        parts are closer to each other than the item is to any, they merge, the heavier keeps its identity, and the
        item opens the row left free. Any other node takes its share into the part that loses least.

        Returns:
            The identity of the part that took the item in its main node (``-1`` if there is none), and the merge
            made there, ``(node, absorbed part, keeping part)``, or ``None``.
        """
        rows = np.flatnonzero(self.active & (weights > 0))
        if len(rows) == 0:
            return -1, None
        main = int(rows[weights[rows].argmax()])
        others = rows[rows != main]
        if len(others):  # each takes its share into the part that loses least by it
            w = weights[others]
            S = self.part_S[others]
            norm = np.linalg.norm(S, axis=-1)
            together = np.linalg.norm(S + (w[:, None] * z)[:, None, :], axis=-1)
            loss = np.where(self.part_ident[others] >= 0, norm + w[:, None] - together, np.inf)
            best = loss.argmin(-1)
            self.part_S[others, best] += w[:, None] * z
            self.part_N[others, best] += w
        return self._write_main_part(main, z, float(weights[main]))

    def _write_main_part(self, k: int, z: np.ndarray, w: float) -> tuple[int, tuple[int, int, int] | None]:
        """The item's own node: a free row, a join, or a merge of two older parts that frees a row for it."""
        C = self.parts
        used = self.part_ident[k] >= 0
        if not used.all():
            r = int((~used).argmax())
            self.part_S[k, r] = w * z
            self.part_N[k, r] = w
            self.part_ident[k, r] = self.part_births[k]
            self.part_births[k] += 1
            return int(self.part_ident[k, r]), None
        sums = np.concatenate([self.part_S[k], (w * z)[None]])  # the parts, and the item as one more
        gram = sums @ sums.T
        norm = np.sqrt(np.maximum(np.diag(gram), 0.0))
        together = np.sqrt(np.maximum(norm[:, None] ** 2 + norm[None, :] ** 2 + 2 * gram, 0.0))
        loss = np.where(np.eye(C + 1, dtype=bool), np.inf, norm[:, None] + norm[None, :] - together)
        first, second = divmod(int(loss.argmin()), C + 1)  # first < second: the item, if in the pair, is the second
        if second == C:  # the item joins a part
            self.part_S[k, first] += w * z
            self.part_N[k, first] += w
            return int(self.part_ident[k, first]), None
        keeper, leaving = (first, second) if self.part_N[k, first] >= self.part_N[k, second] else (second, first)
        merge = (int(self.ident[k]), int(self.part_ident[k, leaving]), int(self.part_ident[k, keeper]))
        self.part_S[k, keeper] += self.part_S[k, leaving]
        self.part_N[k, keeper] += self.part_N[k, leaving]
        self.part_S[k, leaving] = w * z
        self.part_N[k, leaving] = w
        self.part_ident[k, leaving] = self.part_births[k]
        self.part_births[k] += 1
        return int(self.part_ident[k, leaving]), merge

    def read(self, embeddings: np.ndarray, times: np.ndarray, *, projected: bool = False, history: History | None = None,
             candidates: int = 0) -> History:
        """Read a stream in time order and return its history.

        Args:
            embeddings: Sentence embeddings ``[n, D]``, or points ``[n, d]`` with ``projected=True``.
            times: Arrival times ``[n]``, non-decreasing.
            projected: ``embeddings`` are already unit points on the memory's sphere.
            history: A history to continue, for reading a stream in several calls.
            candidates: Also record, for every item, the best ``candidates`` options of its read
                (see :attr:`History.candidates`). ``0`` records none.

        Returns:
            The history of the stream: the node of every item and what is needed to analyse it.
        """
        times = np.asarray(times, dtype=np.float64)
        points = np.asarray(embeddings, dtype=np.float64) if projected else self.project(embeddings)
        if history is not None and candidates and candidates != history.traced:
            raise ValueError(f"the history records {history.traced} candidates per item, not {candidates}")
        self._history = history if history is not None else History(self.config(), candidates=candidates)
        try:
            for z, t in zip(points, times):
                self.step(z, t, projected=True)
        finally:
            result, self._history = self._history, None
        result._finish(self)
        return result

    # --------------------------------------------------------------- inspect

    def nodes(self) -> Nodes:
        """The active nodes and their statistics."""
        centre, kappa, _ = self._density()
        rows = np.flatnonzero(self.active)
        return Nodes(self.ident[rows].copy(), self.N[rows].copy(), kappa[rows], centre[rows], self.born_at[rows].copy())

    def node_parts(self, node: int) -> list[Part]:
        """The parts of an active node, heaviest first (needs ``parts`` > 0)."""
        if not self.parts:
            raise ValueError("this memory keeps no parts: create it with parts > 0")
        rows = np.flatnonzero(self.active & (self.ident == node))
        if len(rows) == 0:
            raise KeyError(f"node {node} is not in memory")
        r = int(rows[0])
        used = np.flatnonzero(self.part_ident[r] >= 0)
        out = [Part(int(self.part_ident[r, c]), float(self.part_N[r, c]),
                    self.part_S[r, c] / max(float(np.linalg.norm(self.part_S[r, c])), 1e-12)) for c in used]
        return sorted(out, key=lambda p: -p.mass)

    def nearest(self, embedding: np.ndarray, k: int = 5, *, projected: bool = False) -> list[tuple[int, float]]:
        """The ``k`` active nodes whose centres are closest to an embedding, by cosine.

        Returns:
            ``(node, cosine)`` pairs, closest first.
        """
        z = np.asarray(embedding, dtype=np.float64) if projected else self.project(embedding)
        nodes = self.nodes()
        cosine = nodes.centre @ z
        order = np.argsort(-cosine)[:k]
        return [(int(nodes.ident[i]), float(cosine[i])) for i in order]

    # ------------------------------------------------------------ save, load

    def save(self, path: str | Path) -> None:
        """Save the configuration, the projection and the state to one ``.npz`` file."""
        p = self.projection
        np.savez(path, config=np.array(repr(self.config())), mean=p.mean if p.fitted else np.zeros(0),
                 components=p.components if p.fitted else np.zeros((0, 0)), S=self.S, N=self.N, n=self.n,
                 active=self.active, ident=self.ident, born_at=self.born_at, births=self.births,
                 clock=np.nan if self.clock is None else self.clock, part_S=self.part_S, part_N=self.part_N,
                 part_ident=self.part_ident, part_births=self.part_births)

    @classmethod
    def load(cls, path: str | Path) -> "Memory":
        """Load a memory saved with :meth:`save`."""
        import ast

        data = np.load(path)
        memory = cls(**ast.literal_eval(str(data["config"])))
        if data["mean"].size:
            memory.projection.mean, memory.projection.components = data["mean"], data["components"]
        for name in ("S", "N", "n", "active", "ident", "born_at", "part_S", "part_N", "part_ident", "part_births"):
            if name in data:
                setattr(memory, name, data[name].copy())
        memory.births = int(data["births"])
        memory.clock = None if np.isnan(data["clock"]) else float(data["clock"])
        return memory
