# %% setup hidden
import numpy as np

from vmfstream import Memory

portal = np.load("portal.npz")
texts, hours, embeddings = portal["texts"], portal["hours"], portal["embeddings"]
reference = np.load("reference.npy")
rng = np.random.default_rng(0)

# %% raw
def random_cosines(x, pairs=20_000):
    u = x / np.linalg.norm(x, axis=1, keepdims=True)
    i, j = rng.integers(0, len(x), size=(2, pairs))
    c = np.einsum("nd,nd->n", u[i], u[j])
    low, high = np.percentile(c, [5, 95])
    return f"mean {c.mean():5.2f}, 90% between {low:5.2f} and {high:4.2f}"


print("development stream, raw:", random_cosines(reference))
print("Portal stream, raw:     ", random_cosines(embeddings))

# %% centred
from vmfstream import Projection

on_dev = Projection(256).fit(reference)
on_portal = Projection(256).fit(embeddings[hours < 24 * 366])  # the Portal's first year, 2016
print("development, fitted on development:", random_cosines(on_dev.transform(reference)))
print("Portal, fitted on development:     ", random_cosines(on_dev.transform(embeddings)))
print("Portal, fitted on Portal 2016:     ", random_cosines(on_portal.transform(embeddings)))

# %% projected hidden
memory = Memory().fit_projection(reference)
z = memory.project(embeddings)

# %% explained
explained = memory.projection.explained
print(f"variance kept by the 256 directions: {explained.sum():.1%}")
print(f"by the first 16: {explained[:16].sum():.1%};  by the first 64: {explained[:64].sum():.1%}")

# %% variance-figure
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 2.4))
ax.plot(np.arange(1, 257), np.cumsum(explained), color="#2F6F9F")
ax.set(xlabel="principal directions kept, d", ylabel="share of variance", ylim=(0, 1))
for side in ("right", "top"):
    ax.spines[side].set_visible(False)
fig.savefig("variance.svg", bbox_inches="tight")

# %% neighbours
history = memory.read(z, hours, projected=True)
same = []
for node in history.largest(200):
    idx = history.items(node)
    a, b = rng.choice(idx, 50), rng.choice(idx, 50)
    same.append(np.einsum("nd,nd->n", z[a], z[b])[a != b])
same = np.concatenate(same)
print("two items of the same node:", f"mean {same.mean():5.2f}, 90% between "
      f"{np.percentile(same, 5):5.2f} and {np.percentile(same, 95):4.2f}")
