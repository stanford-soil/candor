import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from annotate_llm import parse_response  # noqa: E402
from metrics import boundary_f1, pk, windowdiff  # noqa: E402

TURNS = list(range(0, 40))


def test_identical_boundaries_are_perfect():
    ref = {5, 12, 20, 33}
    assert boundary_f1(ref, ref, TURNS)["f1"] == 1.0
    assert pk(ref, ref, TURNS) == 0.0
    assert windowdiff(ref, ref, TURNS) == 0.0


def test_tolerance_allows_near_misses():
    ref, pred = {10, 20}, {11, 22}
    assert boundary_f1(pred, ref, TURNS, tolerance=1)["f1"] == 0.5
    assert boundary_f1(pred, ref, TURNS, tolerance=2)["f1"] == 1.0


def test_matching_is_one_to_one():
    out = boundary_f1({10, 11}, {10}, TURNS, tolerance=1)
    assert out["precision"] == 0.5 and out["recall"] == 1.0


def test_parse_response_drops_unknown_turns():
    text = 'Here you go:\n[{"turn_id": 3, "previous_topic": "a", "new_topic": "b"}, {"turn_id": 999}]'
    out = parse_response(text, set(TURNS))
    assert [b["turn_id"] for b in out] == [3]
