import math

import numpy as np
import pytest

from vmfstream import History, Memory
from vmfstream import vmf
from vmfstream.metrics import bcubed


def stream(seed=0, stories=4, per=30, dim=32, spread=0.15):
    """Points around a few directions, arriving one story after another with overlap."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(stories, dim))
    points, labels, times = [], [], []
    for s in range(stories):
        x = centres[s] + spread * np.linalg.norm(centres[s]) * rng.normal(size=(per, dim)) / math.sqrt(dim)
        points.append(x / np.linalg.norm(x, axis=1, keepdims=True))
        labels += [s] * per
        times.append(s * 24.0 + np.sort(rng.uniform(0, 48, per)))
    order = np.argsort(np.concatenate(times), kind="stable")
    return np.concatenate(points)[order], np.array(labels)[order], np.concatenate(times)[order]


def test_vmf_normaliser_is_finite_at_zero_and_matches_uniform():
    assert np.isclose(vmf.log_normalizer(0.0, 256), vmf.log_uniform(256), atol=1e-4)
    assert np.all(np.diff(vmf.log_normalizer(np.array([1.0, 10, 100, 500]), 256)) < 0)


def test_concentration_is_capped():
    assert vmf.concentration(0.999999, 64, 350.0) == 350.0
    assert vmf.concentration(0.0, 64, 350.0) == 0.0


@pytest.mark.parametrize("hard", [False, True])
def test_recovers_separated_stories(hard):
    z, labels, t = stream()
    memory = Memory(dim=32, half_life=48, max_concentration=200, hard_write=hard)
    history = memory.read(z, t, projected=True)
    assert bcubed(labels, history.node)[2] > 0.9
    assert history.born.sum() == len(np.unique(history.node))


def test_step_is_the_same_as_read():
    z, _, t = stream(1)
    a = Memory(dim=32).read(z, t, projected=True).node
    memory = Memory(dim=32)
    b = [memory.step(zi, ti, projected=True).node for zi, ti in zip(z, t)]
    assert np.array_equal(a, b)


def test_time_order_is_enforced():
    memory = Memory(dim=8)
    memory.step(np.eye(8)[0], 10.0, projected=True)
    with pytest.raises(ValueError):
        memory.step(np.eye(8)[1], 5.0, projected=True)


def test_forgetting_keeps_the_shape_of_a_dormant_node():
    memory = Memory(dim=16, half_life=10, hard_write=True)  # a soft write spreads a sliver of every item to every node
    rng = np.random.default_rng(0)
    for i in range(5):
        x = np.eye(16)[0] + 0.1 * rng.normal(size=16)
        memory.step(x / np.linalg.norm(x), float(i), projected=True)
    before = memory.nodes()
    far = np.eye(16)[5]
    memory.step(far, 100.0, projected=True)  # a new story, ten half-lives later
    after = memory.nodes()
    row = list(after.ident).index(before.ident[0])
    assert np.isclose(after.concentration[row], before.concentration[0])
    assert np.allclose(after.centre[row], before.centre[0])
    assert after.mass[row] < 0.01


def test_expiry_removes_dormant_nodes():
    memory = Memory(dim=16, half_life=10, expiry=0.1)
    memory.step(np.eye(16)[0], 0.0, projected=True)
    memory.step(np.eye(16)[1], 100.0, projected=True)
    assert len(memory.nodes()) == 1


def test_full_memory_evicts_the_lightest_node():
    memory = Memory(dim=256, max_nodes=2)
    for i, t in enumerate([0.0, 1.0, 2.0]):
        memory.step(np.eye(256)[i], t, projected=True)
    assert sorted(memory.nodes().ident.tolist()) == [1, 2]


def test_projection_centres_and_normalises():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 20)) + 5.0
    memory = Memory(dim=4).fit_projection(x)
    z = memory.project(x)
    assert z.shape == (200, 4)
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0)


def test_save_and_load(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 12))
    memory = Memory(dim=6, expiry=0.05, hard_write=True).fit_projection(x)
    memory.read(x[:40], np.arange(40.0))
    memory.save(tmp_path / "m.npz")
    copy = Memory.load(tmp_path / "m.npz")
    a = [memory.step(e, 40.0 + i).node for i, e in enumerate(x[40:])]
    b = [copy.step(e, 40.0 + i).node for i, e in enumerate(x[40:])]
    assert a == b and copy.config() == memory.config()


def test_history_analyses(tmp_path):
    z, labels, t = stream(2)
    history = Memory(dim=32, half_life=48, hard_write=True).read(z, t, projected=True)
    node = history.largest(1)[0]
    grid, mass = history.masses([node], every=12)
    assert mass.shape == (1, len(grid)) and mass.max() > 1
    g, centre, m = history.trajectory(node, every=12)
    assert np.allclose(np.linalg.norm(centre, axis=1), 1.0)
    ex = history.exemplars(node, central=3, diverse=2, duplicate=1.01)  # synthetic stories are tighter than news
    assert len(ex) == 5 and np.all(history.node[ex] == node)
    query = history.points[history.items(node)].mean(0)
    assert history.query(query, k=1)[0][0] == node
    assert node in history.active(float(t[history.items(node)][-1]))
    history.save(tmp_path / "h.npz")
    copy = History.load(tmp_path / "h.npz")
    assert np.array_equal(copy.node, history.node) and copy.config == history.config


def test_bcubed_perfect_and_single_cluster():
    labels = np.array([0, 0, 1, 1])
    assert bcubed(labels, labels) == (1.0, 1.0, 1.0)
    p, r, _ = bcubed(labels, np.zeros(4))
    assert p == 0.5 and r == 1.0


def test_candidates_trace(tmp_path):
    z, _, t = stream(2)
    plain = Memory(dim=32).read(z, t, projected=True)
    history = Memory(dim=32).read(z, t, projected=True, candidates=3)
    assert np.array_equal(plain.node, history.node) and plain.candidates is None
    assert history.candidates.shape == history.advantage.shape == history.posterior.shape == (len(t), 3)
    first = history.candidates[:, 0]
    assert np.array_equal(np.where(history.born, -1, history.node), first)  # the best option is where the item went
    assert np.all(np.diff(np.nan_to_num(history.advantage, neginf=-1e30), axis=1) <= 1e-6)  # best first
    assert np.allclose(history.advantage[history.candidates == -1], 0.0)    # measured against the new-story slot
    assert np.all(history.candidates[0, 1:] == -2)                          # the first item had only the slot
    history.save(tmp_path / "h.npz")
    loaded = History.load(tmp_path / "h.npz")
    assert loaded.traced == 3 and np.array_equal(loaded.candidates, history.candidates)
    plain.save(tmp_path / "p.npz")
    assert "candidates" not in np.load(tmp_path / "p.npz") and History.load(tmp_path / "p.npz").candidates is None


def test_statistics_match_the_memory_with_hard_write():
    z, _, t = stream(3)
    memory = Memory(dim=32, max_concentration=200, hard_write=True)
    history = memory.read(z, t, projected=True)
    nodes = memory.nodes()
    for k, ident in enumerate(nodes.ident):
        mass, kappa, centre = history.statistics(int(ident), [memory.clock])
        assert np.isclose(mass[0], nodes.mass[k], rtol=1e-5)
        assert np.isclose(kappa[0], nodes.concentration[k], rtol=1e-4)
        assert centre[0] @ nodes.centre[k] > 1 - 1e-5
    first = history.times[history.items(int(nodes.ident[0]))[0]]
    assert np.isnan(history.statistics(int(nodes.ident[0]), [first - 1])[0][0])

