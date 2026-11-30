# %% data
import numpy as np

reference = np.load("reference.npy")    # the paper's development stream (Newsfeed, 2015)
benchmark = np.load("benchmark.npz")    # its three test streams, encoded the same way
for name in ("news14", "wcep18", "wcep19"):
    stories = benchmark[f"{name}_stories"]
    print(f"{name}: {len(stories):,} articles, {len(np.unique(stories)):,} stories")

# %% scores
from vmfstream import Memory
from vmfstream.metrics import windowed_bcubed

for config, make in [("Memory()", Memory), ("Memory.main()", Memory.main)]:
    for name in ("news14", "wcep18", "wcep19"):
        hours, stories = benchmark[f"{name}_hours"], benchmark[f"{name}_stories"]
        memory = make().fit_projection(reference)
        history = memory.read(benchmark[f"{name}_embeddings"], hours)
        days = np.round(hours / 24).astype(int)
        p, r, f1 = windowed_bcubed(stories, history.node, days)
        nodes = history.node.max() + 1
        print(f"{config:<14} {name}  P {p:.3f}  R {r:.3f}  F1 {f1:.3f}  {nodes} nodes")

# %% whole
from vmfstream.metrics import bcubed

hours, stories = benchmark["wcep19_hours"], benchmark["wcep19_stories"]
history = Memory().fit_projection(reference).read(benchmark["wcep19_embeddings"], hours)
print("wcep19, whole stream at once: B3 P %.3f  R %.3f  F1 %.3f" % bcubed(stories, history.node))
