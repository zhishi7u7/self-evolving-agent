from __future__ import annotations

from selfevolve.pareto import dominates, objective_vector, pareto_front


def _e(i, acc, macro, train, length):
    return {
        "id": i,
        "val": {"accuracy": acc, "macro_f1": macro},
        "train": {"accuracy": train},
        "length": length,
    }


def test_dominates():
    assert dominates((1.0, 1.0, 1.0, -100), (0.9, 1.0, 1.0, -100))
    assert not dominates((1.0, 1.0, 1.0, -100), (1.0, 1.0, 1.0, -100))
    assert not dominates((0.9, 1.0, 1.0, -100), (1.0, 0.9, 1.0, -100))


def test_pareto_front_keeps_tradeoffs():
    entries = [
        _e(0, 0.9, 0.9, 0.9, 500),
        _e(1, 0.8, 0.8, 0.8, 100),   # shorter but worse -> not dominated
        _e(2, 0.9, 0.9, 0.9, 600),   # dominated by 0
    ]
    front = pareto_front(entries)
    assert {e["id"] for e in front} == {0, 1}


def test_objective_vector_length_minimised():
    e = _e(0, 1.0, 1.0, 1.0, 300)
    assert objective_vector(e) == (1.0, 1.0, 1.0, -300.0)
