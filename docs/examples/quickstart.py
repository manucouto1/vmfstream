# %% load
import numpy as np

portal = np.load("portal.npz")
texts = portal["texts"]
hours = portal["hours"]            # since 2016-01-01
embeddings = portal["embeddings"]  # 1,024 numbers per item
reference = np.load("reference.npy")
print(f"{len(texts):,} items over {hours[-1] / 24:,.0f} days")
print(texts[0])
embeddings.shape, reference.shape

# %% dates
from datetime import date, timedelta

start = date.fromisoformat(str(portal["start"]))

def hours_at(day):
    return (date.fromisoformat(day) - start).days * 24.0

def day_of(t):
    return start + timedelta(hours=float(t))

# %% encode
from vmfstream.encode import SentenceEncoder

encoder = SentenceEncoder()
fresh = encoder.encode(list(texts[:3]))
fresh.shape, float(np.abs(fresh - embeddings[:3]).max())

# %% read
from vmfstream import Memory

memory = Memory()  # the analytic configuration
memory.fit_projection(reference)
history = memory.read(embeddings, hours)
print(f"{history.node.max() + 1:,} nodes born")
print(f"{len(memory.nodes())} in the table at the end")

# %% summary
for s in history.summary()[:5]:
    print(f"node {s.node:>5} {s.size:>5} items",
          f"{day_of(s.first)} to {day_of(s.last)}")

# %% query
query = memory.project(encoder.encode(["Russian invasion of Ukraine"])[0])
matches = history.query(query, time=hours_at("2022-02-24"), k=3)
matches

# %% exemplars
node = matches[0][0]
for i in history.exemplars(node, central=3, diverse=2, until=hours_at("2022-03-26")):
    print(day_of(hours[i]), texts[i][:100])

# %% timeline
from vmfstream.viz import timeline

fig = timeline(history, top=8)
fig.savefig("timeline.svg", bbox_inches="tight")

# %% step
live = Memory().fit_projection(reference)
for e, t in zip(embeddings[:3], hours[:3]):
    print(live.step(e, t))
live.save("memory.npz")
Memory.load("memory.npz").nodes().mass
