"""Words that describe groups of texts: class-based TF-IDF (c-TF-IDF; Grootendorst, 2022), as in the paper.

Each group is one document. A word weighs ``tf * log(1 + A / f)``: its share of the group's words, times the log of
one plus the mean number of words per group over its frequency in all groups. Words frequent in one group and rare
in the others rise; words common to all sink. The tokens are lowercase runs of two or more letters, without stop
words.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

# scikit-learn's English list (from the Glasgow IR group) without the words that carry news content in it (fire,
# bill, interest, system, ...), plus the reporting verbs of news text.
STOP_WORDS = frozenset("""
a about above across after afterwards again against all almost alone along already also although always am among
amongst amoungst an and another any anyhow anyone anything anyway anywhere are around as at back be became because
become becomes becoming been before beforehand behind being below beside besides between beyond both but by can
cannot cant co con could couldnt de do done down due during each eg eight either eleven else elsewhere enough etc
even ever every everyone everything everywhere except few fifteen fifty find first five for former formerly forty
found four from further get give go had has hasnt have he hence her here hereafter hereby herein hereupon hers
herself him himself his how however hundred i ie if in inc indeed into is it its itself keep last latter latterly
least less ltd made many may me meanwhile might mine more moreover most mostly much must my myself namely neither
never nevertheless next nine no nobody none noone nor not nothing now nowhere of off often on once one only onto or
other others otherwise our ours ourselves out over own per perhaps please put rather re same see seem seemed
seeming seems several she should show since six sixty so some somehow someone something sometime sometimes
somewhere still such take ten than that the their them themselves then thence there thereafter thereby therefore
therein thereupon these they third this those though three through throughout thru thus to together too toward
towards twelve twenty two un under until up upon us very via was we well were what whatever when whence whenever
where whereafter whereas whereby wherein whereupon wherever whether which while whither who whoever whole whom whose
why will with within without would yet you your yours yourself yourselves
said says say according
""".split())  # noqa: SIM905 (a word list reads better as text)

_TOKEN = re.compile(r"[^\W\d_]{2,}")


def tokens(text: str) -> list[str]:
    """The words of a text: lowercase runs of two or more letters, stop words removed."""
    return [w for w in _TOKEN.findall(text.lower()) if w not in STOP_WORDS]


def tokenize(texts: Sequence[str]) -> tuple[list[str], list[np.ndarray]]:
    """A vocabulary and, for each text, the indices of its words in it, in order."""
    index: dict[str, int] = {}
    ids = [np.array([index.setdefault(w, len(index)) for w in tokens(t)], dtype=np.int64) for t in texts]
    return list(index), ids


def top_words(groups: Sequence[Sequence[str]], count: int = 5, weights: Sequence[Sequence[float]] | None = None
              ) -> list[list[str]]:
    """The ``count`` words that best tell each group of texts apart from the others, by c-TF-IDF.

    Args:
        groups: The texts of each group.
        count: Words per group.
        weights: Optional weight of each text (for example, its forgotten weight in the memory); 1 by default.

    Returns:
        For each group, its words, best first.
    """
    counts: list[Counter] = []
    for g, texts in enumerate(groups):
        c: Counter = Counter()
        for j, text in enumerate(texts):
            w = 1.0 if weights is None else float(weights[g][j])
            for word in tokens(text):
                c[word] += w
        counts.append(c)
    totals = [sum(c.values()) for c in counts]
    mean = sum(totals) / max(len(counts), 1)
    frequency: Counter = Counter()
    for c in counts:
        frequency.update(c)
    out = []
    for c, total in zip(counts, totals):
        score = {w: n / total * math.log(1 + mean / frequency[w]) for w, n in c.items()} if total else {}
        out.append(sorted(score, key=lambda w: (-score[w], w))[:count])
    return out
