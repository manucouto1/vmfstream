# %% setup hidden
from datetime import date, timedelta

import numpy as np

from vmfstream import Memory

portal = np.load("portal.npz")
texts, hours, embeddings = portal["texts"], portal["hours"], portal["embeddings"]
start = date.fromisoformat(str(portal["start"]))


def hours_at(day):
    return (date.fromisoformat(day) - start).days * 24.0


def day_of(t):
    return start + timedelta(hours=float(t))


memory = Memory().fit_projection(np.load("reference.npy"))
history = memory.read(embeddings, hours)

# %% find
from vmfstream.encode import SentenceEncoder

events = {"COVID-19": ("2020-03-11", "Coronavirus COVID-19 pandemic"),
          "Ukraine": ("2022-02-24", "Russian invasion of Ukraine"),
          "Gaza": ("2023-10-07", "Hamas attack on Israel and war in Gaza")}
queries = memory.project(SentenceEncoder().encode([q for _, q in events.values()]))
nodes = {name: history.query(q, time=hours_at(day), k=1)[0][0] for (name, (day, _)), q in zip(events.items(), queries)}
nodes

# %% masses
grid, mass = history.masses(nodes=list(nodes.values()), every=24)
for (name, node), row in zip(nodes.items(), mass):
    peak = row.argmax()
    print(f"{name:<8} node {node}: peak mass {row[peak]:5.1f} on {day_of(grid[peak])}")

# %% timeline
from vmfstream.viz import timeline

labels = {n: texts[history.exemplars(n, central=1, diverse=0)[0]][:48] + "…" for n in history.largest(8)}
fig = timeline(history, top=8, labels=labels)
fig.savefig("timeline.svg", bbox_inches="tight")

# %% trajectory
grid, centre, mass = history.trajectory(nodes["Ukraine"], every=24)
drift = centre @ centre[0]
for day in (0, 7, 30, 90, len(grid) - 1):
    print(f"{day_of(grid[day])}  cosine with the first centre {drift[day]:.2f}  mass {mass[day]:5.1f}")

# %% statistics
times = hours_at("2022-02-10") + 24 * np.arange(0, 60, 10)
mass, kappa, centre = history.statistics(nodes["Ukraine"], times)
for t, m, k in zip(times, mass, kappa):
    print(f"{day_of(t)}  mass {m:5.1f}  kappa {k:5.0f}")

# %% drift-figure
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 2.6))
for label, node in nodes.items():
    grid, centre, mass = history.trajectory(node, every=24)
    ax.plot((grid - grid[0]) / 24, centre @ centre[0], label=f"{label} (node {node})")
ax.set(xlabel="days since the node was born", ylabel="cosine with first centre")
ax.legend(frameon=False)
fig.savefig("drift.svg", bbox_inches="tight")
