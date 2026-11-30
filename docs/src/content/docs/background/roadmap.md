---
title: Roadmap
description: What is planned after 0.1.
---

**0.1 (this version):** the memory, its history, retrieval, timelines, trajectories and the 3-D sphere.

**Planned:**

- **Granularity without labels.** Read with many configurations side by side and publish, each day, the one whose clusters have the best silhouette over the windows already closed. In the paper this reaches the level of the configuration chosen with development labels, at the cost of reading the stream once per configuration.
- **Parts of a node.** Each node keeps up to a few parts, also as sums, that separate the facets of its story without changing any assignment.
- **A notebook widget** for the sphere and the timeline, from the same component as the standalone page.
- **The adapted encoder** of the paper's main result, as downloadable adapter weights.
- **Narrations.** A short description of each node, written by a language model from the node's exemplars, each sentence citing the items it comes from.
