import numpy as np
import pytest
from test_memory import stream

from vmfstream import History, Memory
from vmfstream.words import tokenize, tokens, top_words


def sub_stream(seed=1):
    """Two stories, each with three sub-stories: a node that should keep several parts."""
    rng = np.random.default_rng(seed)
    dim, out, times = 32, [], []
    for story in range(2):
        centre = rng.normal(size=dim)
        for _ in range(3):
            c = centre + 0.35 * np.linalg.norm(centre) * rng.normal(size=dim) / np.sqrt(dim)
            x = c + 0.08 * np.linalg.norm(c) * rng.normal(size=(25, dim)) / np.sqrt(dim)
            out.append(x / np.linalg.norm(x, axis=1, keepdims=True))
            times.append(story * 200.0 + rng.uniform(0, 72, 25))
    order = np.argsort(np.concatenate(times), kind="stable")
    return np.concatenate(out)[order], np.concatenate(times)[order]


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("parts", [1, 3, 6])
def test_parts_change_no_assignment(hard, parts):
    z, _, t = stream()
    flat = Memory(dim=32, max_concentration=200, hard_write=hard).read(z, t, projected=True)
    zoomed = Memory(dim=32, max_concentration=200, hard_write=hard, parts=parts).read(z, t, projected=True)
    assert np.array_equal(flat.node, zoomed.node) and np.allclose(flat.surprise, zoomed.surprise)
    assert flat.config | {"parts": parts} == zoomed.config


@pytest.mark.parametrize("hard", [False, True])
def test_a_node_is_the_sum_of_its_parts(hard):
    z, t = sub_stream()
    memory = Memory(dim=32, max_concentration=200, hard_write=hard, parts=4)
    for x, s in zip(z, t):
        memory.step(x, s, projected=True)
        rows = memory.active
        assert np.allclose(memory.part_S[rows].sum(1), memory.S[rows])
        assert np.allclose(memory.part_N[rows].sum(1), memory.N[rows])
        assert ((memory.part_ident[rows] >= 0).sum(1) <= 4).all()


def test_the_record_gives_back_the_parts_of_the_state():
    z, t = sub_stream()
    memory = Memory(dim=32, max_concentration=200, hard_write=True, parts=4)
    history = memory.read(z, t, projected=True)
    assert (history.part >= 0).all() and len(history.merges) > 0
    for node in memory.nodes().ident.tolist():
        state = {p.part: p for p in memory.node_parts(node)}
        record = {p.part: p for p in history.parts(int(node), float(t[-1]))}
        assert state.keys() == record.keys()
        for p, q in state.items():
            assert np.isclose(q.mass, record[p].mass) and np.allclose(q.centre, record[p].centre)
    assert sum(len(p.items) for p in history.parts(int(history.node[-1]), float(t[-1]))) == \
        len(history.items(int(history.node[-1])))


def test_parts_separate_sub_stories():
    z, t = sub_stream()
    memory = Memory(dim=32, max_concentration=200, hard_write=True, parts=3)
    memory.read(z, t, projected=True)
    largest = memory.nodes().ident[memory.nodes().mass.argmax()]
    assert len(memory.node_parts(int(largest))) == 3


def test_parts_survive_save_and_load(tmp_path):
    z, t = sub_stream()
    memory = Memory(dim=32, parts=3, hard_write=True)
    history = memory.read(z, t, projected=True)
    memory.save(tmp_path / "m.npz")
    history.save(tmp_path / "h.npz")
    again, record = Memory.load(tmp_path / "m.npz"), History.load(tmp_path / "h.npz")
    assert np.array_equal(again.part_ident, memory.part_ident) and np.allclose(again.part_S, memory.part_S)
    assert np.array_equal(record.part, history.part) and np.array_equal(record.merges, history.merges)


def test_without_parts():
    z, _, t = stream()
    memory = Memory(dim=32)
    history = memory.read(z, t, projected=True)
    assert (history.part == -1).all() and history.merges.shape == (0, 4)
    with pytest.raises(ValueError):
        memory.node_parts(0)
    with pytest.raises(ValueError):
        history.parts(0, float(t[-1]))


def test_words():
    assert tokens("The Prime Minister said: 3 ministers resign in Kyiv") == ["prime", "minister", "ministers",
                                                                           "resign", "kyiv"]
    vocabulary, ids = tokenize(["fire in Lisbon", "Lisbon fire again"])
    assert vocabulary == ["fire", "lisbon"] and [i.tolist() for i in ids] == [[0, 1], [1, 0]]
    words = top_words([["earthquake hits Turkey", "Turkey earthquake toll rises"], ["election in Brazil",
                                                                                   "Brazil election runoff"]], 2)
    assert words == [["earthquake", "turkey"], ["brazil", "election"]]
