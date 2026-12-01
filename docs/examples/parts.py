# %% setup hidden
import math
from datetime import date

import numpy as np

from vmfstream import Memory

portal = np.load("portal.npz")
texts, hours, embeddings = portal["texts"], portal["hours"], portal["embeddings"]
start = date.fromisoformat(str(portal["start"]))
reference = np.load("reference.npy")


def hours_at(day):
    return (date.fromisoformat(day) - start).days * 24.0


def weights(history, items, time):
    """What the memory still keeps of each item at that time: its share, forgotten with the half-life."""
    return history.share[items] * np.exp((history.times[items] - time) * math.log(2) / history.half_life)


# %% read
memory = Memory(parts=6).fit_projection(reference)
history = memory.read(embeddings, hours)
flat = Memory().fit_projection(reference).read(embeddings, hours)
print("same nodes as Memory():", np.array_equal(history.node, flat.node))
print("merges of parts recorded:", len(history.merges))

# %% node-parts
time = hours_at("2022-03-04")  # the end of 3 March 2022
item = next(i for i, text in enumerate(texts) if "has begun a ground offensive in the Kherson" in text)
node = int(history.node[item])
parts = history.parts(node, time)
for p in parts:
    print(f"part {p.part:3d}  mass {p.mass:5.2f}  {len(p.items):3d} items")

# %% part-words
from vmfstream.words import top_words

words = top_words([[texts[i] for i in p.items] for p in parts], count=3,
                  weights=[weights(history, p.items, time) for p in parts])
for p, w in zip(parts, words):
    central = p.items[np.argmax(history.points[p.items] @ p.centre)]
    print(f"{' · '.join(w):<34} {texts[central][:70]}…")

# %% node-words
alive = history.active(time)
nodes = sorted(alive, key=alive.get, reverse=True)
groups = [history.items(k, time) for k in nodes]
words = top_words([[texts[i] for i in g] for g in groups], count=3, weights=[weights(history, g, time) for g in groups])
for k, w in list(zip(nodes, words))[:6]:
    print(f"mass {alive[k]:5.1f}  {' · '.join(w)}")

# %% state
largest = int(memory.nodes().ident[memory.nodes().mass.argmax()])
for p in memory.node_parts(largest):
    print(f"part {p.part:4d}  mass {p.mass:5.2f}  centre {p.centre.shape}")
