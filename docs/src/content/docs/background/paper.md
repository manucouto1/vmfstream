---
title: The paper
description: Where the model comes from and what was measured.
---

vmfstream implements the memory introduced in the paper *vmfstream: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales*, a preprint by Manuel Couto Pintos (2026). The arXiv identifier will be added when it is announced.

## What was measured

On the standard benchmark of online story discovery (News14, WCEP18 and WCEP19), scored on sliding seven-day windows:

- **With nothing trained**, the analytic memory, `Memory()` with the published `all-roberta-large-v1` encoder, is above every training-free method compared, in B³ F1, AMI and ARI on all three test sets. It stays below SCStory, which trains its encoder on each test stream, by 0.005 to 0.026 in B³ F1.
- **With the encoder adapted once** on news events of a disjoint year (2016), and the main configuration, `Memory.main()`, a single memory reaches B³ F1 0.899, 0.861 and 0.877, above SCStory and HRSTORY on every metric and test set. The adapted encoder is not distributed with vmfstream yet.
- **Gradient learning on the stream itself**, a trained projection, a learned prior or an encoder adapted on the test stream, did not pass its gates. vmfstream ships only what worked.

## Reproduction

vmfstream is a NumPy reimplementation of the paper's PyTorch code. `scripts/compare_reference.py` reads the paper's development stream with both. In double precision they assign every item to the same node, in both configurations. In the paper's single precision, the hard write still gives identical assignments; the soft write, which spreads a sliver of every item over every node, differs on about a tenth of the items and ends at a similar score.
