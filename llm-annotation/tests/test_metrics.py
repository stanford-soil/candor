import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from annotate_llm import parse_response  # noqa: E402
from metrics import auc, boundary_f1, pk, score, windowdiff  # noqa: E402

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


def test_auc_rewards_higher_scores_on_reference_boundaries():
    ref = {10, 20, 30}
    good = {10: 0.9, 20: 0.8, 30: 0.7, 5: 0.1}
    bad = {5: 0.9, 15: 0.8, 25: 0.7, 10: 0.1}
    assert auc(good, ref, TURNS, tolerance=0) == 1.0
    assert auc(bad, ref, TURNS, tolerance=0) < auc(good, ref, TURNS, tolerance=0)


def test_count_matched_f1_ignores_how_many_the_method_marks():
    ref = {10, 20}
    scores = {10: 0.9, 20: 0.8, 3: 0.2, 7: 0.2, 33: 0.2}
    assert score(scores, ref, TURNS)["count_matched_f1"] == 1.0


def test_parse_response_keeps_confidence():
    out = parse_response('[{"turn_id": 4, "confidence": 0.7, "new_topic": "work"}]', set(TURNS))
    assert out[0]["confidence"] == 0.7
