"""Tests for evaluation metric functions."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.metrics import (
    extract_gsm_answer,
    extract_gsm_target,
    f1_score,
    gsm_accuracy,
    math_equivalence,
    multi_choice_accuracy,
    perplexity,
    ppl_score,
    single_choice_accuracy,
)


def test_single_choice_accuracy_direct():
    assert single_choice_accuracy("A", "A") == 1.0
    assert single_choice_accuracy("B", "A") == 0.0


def test_single_choice_accuracy_with_text():
    assert single_choice_accuracy("A. The answer is A", "A") == 1.0
    # "The answer is B" - first char is 'T', not a choice letter,
    # but 'B' is found in the output via substring search
    assert single_choice_accuracy("The answer is B.", "B") == 1.0


def test_single_choice_accuracy_wrong():
    assert single_choice_accuracy("C", "A") == 0.0


def test_gsm_answer_extraction():
    assert extract_gsm_answer("The answer is 42. #### 42") == "42"
    assert extract_gsm_answer("5 + 3 = 8") == "8"
    assert extract_gsm_answer("No number here") == "[invalid]"


def test_gsm_accuracy():
    assert gsm_accuracy("#### 42", "#### 42") == 1.0
    assert gsm_accuracy("#### 42", "#### 43") == 0.0
    assert gsm_accuracy("The answer is 100", "#### 100") == 1.0


def test_multi_choice_accuracy():
    assert multi_choice_accuracy("AB", "AB") == 1.0
    assert multi_choice_accuracy("A", "AB") == 0.0
    assert multi_choice_accuracy("ABC", "AB") == 1.0


def test_perplexity():
    assert perplexity(0.0) == 1.0
    assert abs(perplexity(1.0) - 2.718281828) < 0.01


def test_ppl_score():
    # Lower loss should give higher score
    assert ppl_score(0.1) > ppl_score(1.0)
    assert ppl_score(0.0) > 0


def test_f1_score():
    assert f1_score("the cat sat on the mat", "the cat sat on the mat") == 1.0
    assert f1_score("hello world", "goodbye world") > 0.0
    assert f1_score("hello", "goodbye") == 0.0


def test_math_equivalence():
    assert math_equivalence("42", "42") == 1.0
    assert math_equivalence("$42$", "42") == 1.0
    assert math_equivalence("42.0", "42.0") == 1.0
    assert math_equivalence("42", "43") == 0.0


if __name__ == "__main__":
    test_single_choice_accuracy_direct()
    test_single_choice_accuracy_with_text()
    test_single_choice_accuracy_wrong()
    test_gsm_answer_extraction()
    test_gsm_accuracy()
    test_multi_choice_accuracy()
    test_perplexity()
    test_ppl_score()
    test_f1_score()
    test_math_equivalence()
    print("All tests passed!")
