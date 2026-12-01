"""vmfstream: online story discovery with a memory of von Mises-Fisher nodes.

The memory reads a stream of texts one at a time and assigns each to a node on arrival, by
adding and forgetting statistics. Nothing is trained while it reads.
"""

from vmfstream.history import History, NodeSummary, PartSummary
from vmfstream.memory import Memory, Nodes, Part, Step
from vmfstream.projection import Projection

__all__ = ["History", "Memory", "NodeSummary", "Nodes", "Part", "PartSummary", "Projection", "Step"]
__version__ = "0.1.0.dev0"
