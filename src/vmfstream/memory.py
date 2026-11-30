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
    ):
        self.alpha = alpha
        self.prior_mass = prior_mass
        self.half_life = half_life
        self.max_concentration = max_concentration
        self.max_nodes = max_nodes
        self.dim = dim
        self.expiry = expiry
        self.hard_write = hard_write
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
                    expiry=self.expiry, hard_write=self.hard_write)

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
        else:
            row = int(posterior[1:].argmax())
        self.clock = time

        node = int(self.ident[row])
        step = Step(node=node, born=born, probability=float(posterior[0] if born else posterior[1 + row]),
                    new_story=float(posterior[0]), surprise=float(-total))
        if self._history is not None:
            self._history._record(time, z, step, float(written[0] if born else weights[row]), trace)
        return step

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
                 clock=np.nan if self.clock is None else self.clock)

    @classmethod
    def load(cls, path: str | Path) -> "Memory":
        """Load a memory saved with :meth:`save`."""
        import ast

        data = np.load(path)
        memory = cls(**ast.literal_eval(str(data["config"])))
        if data["mean"].size:
            memory.projection.mean, memory.projection.components = data["mean"], data["components"]
        for name in ("S", "N", "n", "active", "ident", "born_at"):
            setattr(memory, name, data[name].copy())
        memory.births = int(data["births"])
        memory.clock = None if np.isnan(data["clock"]) else float(data["clock"])
        return memory
