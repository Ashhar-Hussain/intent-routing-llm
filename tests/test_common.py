import numpy as np

from src.common import add_typos, is_exact_label, label_from_text, scores

NAMES = ["activate_my_card", "card_arrival", "Refund_not_showing_up", "pending_top_up"]


def test_add_typos_is_deterministic_and_changes_some_words():
    text = "I ordered a replacement card three weeks ago and it still has not arrived"
    noisy = add_typos(text, rate=0.5)
    assert noisy == add_typos(text, rate=0.5)
    assert noisy != text
    assert len(noisy.split(" ")) == len(text.split(" "))


def test_add_typos_rate_zero_keeps_text():
    text = "Where is my new card?"
    assert add_typos(text, rate=0.0) == text


def test_label_from_text_exact_any_case_and_fallback():
    assert label_from_text("card_arrival", NAMES) == 1
    assert label_from_text(" Card arrival.", NAMES) == 1
    assert label_from_text("refund_not_showing_up", NAMES) == 2
    assert label_from_text("my top up is pending", NAMES) == 3


def test_is_exact_label():
    assert is_exact_label("Refund_Not_Showing_Up", NAMES)
    assert not is_exact_label("refund", NAMES)


def test_scores_perfect_prediction():
    y = np.array([0, 1, 2, 3] * 10)
    out = scores(y, y, n_boot=50)
    assert out["accuracy"] == 1.0
    assert out["macro_f1"] == 1.0
    assert out["accuracy_ci"] == [1.0, 1.0]
