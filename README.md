# vmfstream

Online story discovery with a memory of von Mises-Fisher nodes. The memory reads a stream of
texts one at a time and assigns each to a node on arrival, by adding and forgetting statistics:
nothing is trained while it reads. It comes with tools to retrieve themes, follow nodes over
time and see the memory's space in 3-D.

```python
from vmfstream import Memory

memory = Memory.main()                     # expiry 0.1, hard write, cap 350
memory.fit_projection(reference_embeddings)
history = memory.read(embeddings, hours)   # one node per item
history.query(memory.project(query_embedding), time=hours_of_interest)
```

Documentation: sources in `docs/` (Starlight); the built site lives in the branch `doc`,
regenerated with `scripts/publish_docs.sh --push`. Status: pre-release, private.

## License

Apache License 2.0 (`LICENSE`). Commercial use is allowed; redistributions must keep the copyright
notice and the `NOTICE` file. To cite vmfstream, see `CITATION.cff`.
