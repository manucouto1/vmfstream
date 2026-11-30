"""Build the documentation's demo with vmfstream itself: the Wikipedia Current Events Portal, 2016-2024 (CC BY-SA).

The encoded stream and the development stream come from the research repository, read by path. Run from its environment:

  PYTHONPATH=/path/to/vmfstream/src:. .venv/bin/python /path/to/vmfstream/scripts/build_demo.py /path/to/vmfstream/docs/public/demo
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from engrama.cli import EncodedStreams, read_stories
from engrama.model.encoder import SegmentEncoder
from vmfstream import History, Memory
from vmfstream.viz import explorer_html, sphere_layout, timeline

QUERIES = [("2016-11-08", "United States presidential election"), ("2020-03-11", "Coronavirus COVID-19 pandemic"),
           ("2022-02-24", "Russian invasion of Ukraine"), ("2023-10-07", "Hamas attack on Israel and war in Gaza")]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    portal = EncodedStreams(Path("runs/cache/portal-sbert.pt"))
    embeddings, times, _ = portal[0]
    stream, _, start = read_stories(portal.source)
    titles = [" ".join(t.split()) for t in stream["titles"]]
    start = datetime.fromtimestamp(float(start), timezone.utc)
    reference = EncodedStreams(Path("runs/cache/newsfeed-eng2015-sbert.pt"))[0][0].numpy()

    memory = Memory().fit_projection(reference)  # the analytic configuration, chosen on development
    cache = Path(__file__).resolve().parents[1] / ".cache/demo"
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "portal-history-trace.npz").exists():
        history = History.load(cache / "portal-history-trace.npz")
    else:  # the three best options of every read are kept for the explorer's item inspector
        history = memory.read(embeddings.numpy(), times.numpy(), candidates=3)
        history.save(cache / "portal-history-trace.npz")
    print(len(history), "items,", len(np.unique(history.node)), "nodes")

    encoder = SegmentEncoder(torch.load("runs/cache/portal-sbert.pt", weights_only=True)["encoder"])
    with torch.no_grad():
        query_embeddings = encoder.encode_sentences([[q] for _, q in QUERIES]).numpy()
    found = []
    for (date, query), e in zip(QUERIES, query_embeddings):
        hours = (datetime.fromisoformat(date).replace(tzinfo=timezone.utc) - start).total_seconds() / 3600
        matches = history.query(memory.project(e), time=hours, k=3)
        node, cosine = matches[0]
        born = start + timedelta(hours=float(history.times[history.items(node)[0]]))
        found.append({"date": date, "query": query, "matches": [{"node": n, "cosine": round(c, 3)} for n, c in matches],
                      "exemplars": [titles[i] for i in history.exemplars(node, central=3, diverse=0, until=hours + 720)],
                      "born": born.date().isoformat(), "size": int(len(history.items(node)))})
        print(found[-1]["query"], matches)
    (out / "queries.json").write_text(json.dumps(found, ensure_ascii=False, indent=1))

    labels = {n: (titles[int(history.exemplars(n, central=1, diverse=0)[0])][:48] + "…") for n in history.largest(8)}
    fig = timeline(history, top=8, labels=labels)
    fig.savefig(out / "timeline-portal.svg", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    for entry, colour in zip(found[1:], ["#2F6F9F", "#D08C2E", "#3B7D4F"]):
        node = entry["matches"][0]["node"]
        grid, centre, mass = history.trajectory(node, every=24)
        ax.plot((grid - grid[0]) / 24, centre @ centre[0], color=colour, label=f"{entry['query']} (node {node})")
    ax.set_xlabel("days since the node was born")
    ax.set_ylabel("cosine with its first centre")
    ax.legend(frameon=False, fontsize=8)
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    fig.savefig(out / "trajectory-portal.svg", bbox_inches="tight")
    plt.close(fig)

    if (cache / "portal-layout.npy").exists():
        layout = np.load(cache / "portal-layout.npy")
    else:
        layout = sphere_layout(history)
        np.save(cache / "portal-layout.npy", layout)
    day = int((datetime(2022, 3, 3, tzinfo=timezone.utc) - start).days)
    explorer_html(history, out / "explorer-portal.html", layout=layout, titles=titles, start=start, initial_day=day,
                  title="Wikipedia Current Events Portal, 2016–2024")
    print("written to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
