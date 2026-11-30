# %% setup hidden
import numpy as np

from vmfstream import Memory

portal = np.load("portal.npz")
texts, hours, embeddings = portal["texts"], portal["hours"], portal["embeddings"]
reference = np.load("reference.npy")

# %% project
memory = Memory().fit_projection(reference)
points = memory.project(embeddings)
points.shape, np.linalg.norm(points[:3], axis=1)

# %% read-projected
history = memory.read(points, hours, projected=True)
history.node[:12]

# %% step
fresh = Memory().fit_projection(reference)
for i in range(4):
    print(fresh.step(embeddings[i], hours[i]))

# %% continue
split = Memory().fit_projection(reference)
first = split.read(embeddings[:20_000], hours[:20_000])
both = split.read(embeddings[20_000:], hours[20_000:], history=first)
len(both), bool(np.array_equal(both.node, history.node))

# %% nodes
nodes = memory.nodes()
order = np.argsort(-nodes.mass)[:5]
for i in order:
    print(f"node {nodes.ident[i]:>5}  mass {nodes.mass[i]:6.2f}  kappa {nodes.concentration[i]:5.0f}")
len(nodes), nodes.centre.shape

# %% save
import os

memory.save("memory.npz")
history.save("history.npz")
print(f"memory.npz  {os.path.getsize('memory.npz') / 1e6:.1f} MB")
print(f"history.npz {os.path.getsize('history.npz') / 1e6:.1f} MB")

# %% speed
import time

timed = Memory().fit_projection(reference)
begin = time.perf_counter()
timed.read(points[:5_000], hours[:5_000], projected=True)
print(f"{(time.perf_counter() - begin) / 5_000 * 1e3:.2f} ms per item")
