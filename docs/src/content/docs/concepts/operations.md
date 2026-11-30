---
title: Operations
description: Index, assign, insert, create, delete, retrieve, reconstruct, and where each lives in the API.
---

| Operation | Mechanism | API | Cost |
|---|---|---|---|
| **Index** | There is no separate index. A node's key is its centre $\mu_k$, recomputed from $S_k$ when needed; searching is comparing with the `max_nodes` centres. | | $O(Kd)$ |
| **Assign** | Posterior over the nodes and *new story* ([The read](../reading/)). | `Memory.step`, `Memory.read` | $O(Kd)$ |
| **Insert** | Add $z$ to $S$ and 1 to $N$ of the winning node, or spread it with soft write. | inside `step` | $O(Kd)$ |
| **Create** | Birth: a free row with $S = z$, $N = 1$, $n = n_0$. | inside `step`; `Step.born` | $O(d)$ |
| **Update** | Not a separate operation: every insertion moves the centre and changes the concentration of its node. | | |
| **Delete** | Gradual forgetting (always), expiry below a mass (`expiry`), and eviction of the lightest node when the table is full and another is born. | `History.ended` records when each node left | $O(K)$ |
| **Nearest nodes now** | Cosine between a query and the centres of the active nodes. | `Memory.nearest` | $O(Kd)$ |
| **Retrieve by query at a date** | Cosine between a query and the centre of each node's items in a window around the date. | `History.query` | $O(n)$ |
| **Items of a node** | From the record, not from the memory. | `History.items`, `History.exemplars` | $O(n)$ |
| **Nodes alive at a date** | Forgotten mass of each node at that time, from the record. | `History.active` | $O(n)$ |
| **Reconstruct** | The statistics are sums, so a node's mass and centre at any past time are recomputed from the record: exactly with hard write, from each item's share in its own node with soft write. | `History.masses`, `History.trajectory` | $O(n)$ |
| **Merge** | Possible and exact, by adding $S$, $N$ and $n$. Not provided: in the paper's error analysis, merging nodes with similar centres would merge mostly different stories. | | |

With `max_nodes = 256` and `d = 256`, a step compares the item with 256 centres of 256 numbers: about 0.4 ms in NumPy on one CPU thread, independent of how many items came before. In practice the sentence encoder costs far more per item.
