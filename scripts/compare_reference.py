"""Compare vmfstream with the research implementation (torch) on the development stream of the paper.

Run from the research repository's environment, which has torch and the encoded streams:

  PYTHONPATH=/path/to/vmfstream/src .venv/bin/python /path/to/vmfstream/scripts/compare_reference.py [main]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from engrama.cli import EncodedStreams
from engrama.config import MemoryConfig, ModelConfig
from engrama.model.engrama import Engrama

from vmfstream import Memory
from vmfstream.metrics import bcubed

main = len(sys.argv) > 1 and sys.argv[1] == "main"
embeddings, times, stories = EncodedStreams(Path("runs/cache/newsfeed-eng2015-sbert.pt"))[0]
options = dict(alpha=0.01, prior_mass=1.0, half_life=48.0, max_nodes=256,
               max_concentration=350.0 if main else 500.0, expiry=0.1 if main else 0.0)
cfg = ModelConfig(embed_dim=embeddings.shape[1], latent_dim=256,
                  memory=MemoryConfig(**options, write_gate="hard" if main else "soft"))
reference = Engrama(cfg)
reference.projection.fit_principal_components(embeddings)
with torch.no_grad():
    out, _ = reference(embeddings[None], times[None], learned_prior=False)
ref_node = out.node[0].numpy()

memory = Memory(**options, dim=256, hard_write=main).fit_projection(embeddings.numpy())
start = time.perf_counter()
history = memory.read(embeddings.numpy(), times.numpy())
elapsed = time.perf_counter() - start

agree = (history.node == ref_node).mean()
print(f"{'main' if main else 'analytic'}: {len(history)} items, {elapsed / len(history) * 1e3:.2f} ms/item")
print(f"same node as the reference: {agree:.4f}; nodes {history.node.max() + 1} vs {ref_node.max() + 1}")
print("B3 over the whole stream, vmfstream:", np.round(bcubed(stories.numpy(), history.node), 4))
print("B3 over the whole stream, reference:", np.round(bcubed(stories.numpy(), ref_node), 4))
