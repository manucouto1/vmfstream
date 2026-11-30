# %% setup hidden
import numpy as np

from vmfstream import Memory

portal = np.load("portal.npz")
texts, hours, embeddings = portal["texts"], portal["hours"], portal["embeddings"]
reference = np.load("reference.npy")

# %% read
memory = Memory().fit_projection(reference)
history = memory.read(embeddings, hours)

# %% state
nodes = memory.nodes()
live = nodes.mass >= 0.1
at_cap = nodes.concentration >= memory.max_concentration - 1e-6
print(f"{len(nodes)} rows in use; {live.sum()} hold a mass of at least 0.1, the rest are fading")
print(f"live nodes at the cap of {memory.max_concentration:.0f}: {at_cap[live].mean():.0%}, "
      f"holding {nodes.mass[live & at_cap].sum() / nodes.mass[live].sum():.0%} of the live mass")
print(f"median kappa of the live nodes: {np.median(nodes.concentration[live]):.0f}")

# %% posterior
chosen = np.array([history.share[i] for i in range(len(history))])
print(f"items whose node took over 99% of the posterior: {np.mean(chosen > 0.99):.1%}")
print(f"items whose node took under 60%:                 {np.mean(chosen < 0.6):.1%}")

# %% surprise
print(f"births: {history.born.sum():,} of {len(history):,} items ({history.born.mean():.1%})")
print(f"mean surprise, item that opened a node: {history.surprise[history.born].mean():7.1f} nats")
print(f"mean surprise, item that joined one:    {history.surprise[~history.born].mean():7.1f} nats")

# %% lifetimes
summary = history.summary()
life = np.array([(s.last - s.first) / 24 for s in summary])
size = np.array([s.size for s in summary])
print(f"nodes with one item: {np.mean(size == 1):.0%};  with 10 or more: {np.mean(size >= 10):.0%}")
print("days between first and last item, nodes of 10+: median",
      round(float(np.median(life[size >= 10])), 1), " longest", round(float(life.max())))

# %% main
main = Memory.main().fit_projection(reference)
other = main.read(embeddings, hours)
ended = np.array([other.ended.get(s.node, np.inf) for s in other.summary()])
print(f"Memory.main(): {other.node.max() + 1:,} nodes born, "
      f"{np.isfinite(ended).sum():,} left the memory, "
      f"{len(main.nodes())} active at the end")
