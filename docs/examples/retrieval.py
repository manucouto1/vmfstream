# %% setup hidden
from datetime import date, timedelta

import numpy as np

from vmfstream import Memory
from vmfstream.encode import SentenceEncoder

portal = np.load("portal.npz")
texts, hours, embeddings = portal["texts"], portal["hours"], portal["embeddings"]
start = date.fromisoformat(str(portal["start"]))


def hours_at(day):
    return (date.fromisoformat(day) - start).days * 24.0


def day_of(t):
    return start + timedelta(hours=float(t))


memory = Memory().fit_projection(np.load("reference.npy"))
history = memory.read(embeddings, hours)
encoder = SentenceEncoder()

# %% query
query = memory.project(encoder.encode(["Russian invasion of Ukraine"])[0])
history.query(query, time=hours_at("2022-02-24"), k=3)

# %% events
events = [("2020-03-11", "Coronavirus COVID-19 pandemic"),
          ("2022-02-24", "Russian invasion of Ukraine"),
          ("2023-10-07", "Hamas attack on Israel and war in Gaza"),
          ("2016-11-08", "United States presidential election")]
queries = memory.project(encoder.encode([q for _, q in events]))
for (day, text), q in zip(events, queries):
    (node, cosine), (_, second) = history.query(q, time=hours_at(day), k=2)
    items = history.items(node)
    print(f"{text[:38]:<38} node {node:>5}  cosine {cosine:.3f} (next {second:.3f})  "
          f"born {day_of(hours[items[0]])}  {len(items):>5} items")

# %% miss
node = history.query(queries[3], time=hours_at("2016-11-08"), k=1)[0][0]
for i in history.exemplars(node, central=3, diverse=0):
    print(day_of(hours[i]), texts[i][:110])

# %% exemplars
ukraine = history.query(queries[1], time=hours_at("2022-02-24"), k=1)[0][0]
for i in history.exemplars(ukraine, central=3, diverse=2, until=hours_at("2022-03-26")):
    print(day_of(hours[i]), texts[i][:110])

# %% active
alive = history.active(hours_at("2022-03-01"), min_mass=0.1)
print(len(alive), "nodes alive on 2022-03-01; the five heaviest:")
for node, mass in sorted(alive.items(), key=lambda x: -x[1])[:5]:
    first = history.exemplars(node, central=1, diverse=0, until=hours_at("2022-03-01"))[0]
    print(f"node {node:>5}  mass {mass:5.1f}  {texts[first][:80]}")

# %% nearest
memory.nearest(encoder.encode(["Fall of the Assad regime in Syria"])[0], k=3)

# %% nearest-text
node = memory.nearest(encoder.encode(["Fall of the Assad regime in Syria"])[0], k=1)[0][0]
for i in history.exemplars(node, central=2, diverse=0):
    print(day_of(hours[i]), texts[i][:110])
