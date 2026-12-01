# vmfstream

**Gradient-free online story discovery in ~1 MB of state.**

**vmfstream** clusters incoming news articles into stories one by one as they arrive, with no online training, no
GPUs and no growing buffers. It maintains a memory of von Mises–Fisher nodes that updates and forgets sufficient
statistics in a single pass on a single CPU thread, keeping its entire state in a compact ~1 MB table that you can
inspect, save, and resume at any point.

![The memory explorer on 3 March 2022: nine years of the Wikipedia Current Events Portal, read by vmfstream](docs/public/explorer/preview.png)

*The memory explorer: nine years of the Wikipedia Current Events Portal, day by day. The sphere holds the items the
memory still remembers, coloured by story; the timeline, the mass of each story; the table, the memory's rows on
the chosen day; the inspector, any story or item.*

## What it does

- **One item at a time.** Each text is compared with every story in memory and with a slot for a new one, and
  assigned on arrival: about half a millisecond per item on one CPU thread, whatever the length of the stream.
- **Nothing trained while reading.** A story is three additive statistics. Adding an item is a sum, forgetting is a
  product; the only fitted part is a principal-component projection, computed once on another sample.
- **Tools around the memory.** Retrieve the stories of a theme at a given time, follow a story's centre as it
  drifts, pick exemplars, score against labels, and explore a whole stream in the browser.

## Install

vmfstream is not on PyPI yet. From a clone of this repository:

```bash
pip install -e ".[all]"   # the memory, plus the sentence encoder (encode) and the viewers (viz)
```

The memory itself needs only NumPy; `encode` adds sentence-transformers and `viz` adds matplotlib and umap-learn.

## Quickstart

```python
from vmfstream import Memory
from vmfstream.encode import SentenceEncoder

encoder = SentenceEncoder()                     # sentence embeddings, 1,024 numbers per text
embeddings = encoder.encode(texts)              # the stream, in arrival order
reference = encoder.encode(other_texts)         # another sample, to fit the projection on

memory = Memory().fit_projection(reference)     # the analytic configuration
history = memory.read(embeddings, hours)        # one story per item; times in hours

for s in history.summary()[:5]:                 # the largest stories, each with its most central item
    print(s.node, s.size, texts[history.exemplars(s.node, central=1, diverse=0)[0]])

query = memory.project(encoder.encode(["Russian invasion of Ukraine"])[0])
history.query(query, time=hours_at_date, k=3)   # the stories closest to a theme around a time
```

On the Portal stream (49,090 items, 2016–2024) `Memory()` opens 7,075 stories; `Memory.main()` adds expiry and a
hard write. The memory can also be fed item by item with `memory.step(embedding, time)`, saved and loaded.

## Explore your own stream

Read the stream as usual, then open the explorer on it, served from your machine:

```python
from vmfstream.viz import serve

points = memory.project(embeddings)
history = memory.read(points, hours, projected=True, candidates=3)  # keep the options of every read
serve(history, points=points, titles=texts, start=first_date)      # opens the page; Ctrl-C to stop
```

The bar at the top offers the two presets and the main settings (half-life, concentration cap, `alpha`, expiry,
write). Choosing one that has not been read yet makes the library read the stream with it, and the page switches to
the new reading when it is done. `explorer_html` writes the same page as a single HTML file, to share.

## Documentation

The sources are in `docs/` (Starlight): concepts, guides with real outputs, and the API reference. The built site is
in the branch `doc` (`scripts/publish_docs.sh`); open it through a web server (`python3 -m http.server`).

## Author

Manuel Couto Pintos, CiTIUS (Centro Singular de Investigación en Tecnoloxías Intelixentes), Universidade de Santiago
de Compostela.

## Citation

If you use vmfstream, please cite the paper:

```bibtex
@article{coutopintos2026vmfstream,
  title   = {vmfstream: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales},
  author  = {Couto Pintos, Manuel},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

<!-- TODO: arXiv identifier, year and final title once the paper is posted. -->

To cite the software itself, see `CITATION.cff`.

## License

Apache License 2.0 (`LICENSE`). Commercial use is allowed; redistributions must keep the copyright notice and the
`NOTICE` file.
