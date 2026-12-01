---
title: Roadmap
description: What is planned after 0.1.
---

**0.1 (this version):** the memory, its history, retrieval, timelines, trajectories, the parts of each node, c-TF-IDF words and the 3-D explorer.

**Planned:**

- **Granularity without labels.** Read with many configurations side by side and publish, each day, the one whose clusters have the best silhouette over the windows already closed. In the paper this reaches the level of the configuration chosen with development labels, at the cost of reading the stream once per configuration.
- **A notebook widget** for the sphere and the timeline, from the same component as the standalone page.
- **The adapted encoder** of the paper's main result, as downloadable adapter weights.
- **Narrations.** A short description of each node, written by a language model from the node's exemplars, each sentence citing the items it comes from.
