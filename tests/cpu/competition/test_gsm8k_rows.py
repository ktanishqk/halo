"""GSM8K rows keep the official answer's final number in the last box, and the two splits do not share questions."""

import pytest

from tests.common.repo import load_script_module

rows = load_script_module("scripts/competition/gsm8k_rows.py", "gsm8k_rows_under_test")


def test_the_boxed_target_is_the_grader_final_answer():
    """Commas and ``$`` drop, the rationale stays, and the ``####`` line is not what the model is trained to emit."""
    answer = "Janet sells 9 eggs.\n9 * 2 = 18\n#### $1,200"
    built = rows.build_gsm8k_row("How much did Janet make?", answer)
    assert rows.gsm8k_final_answer(answer) == "1200"
    assistant = built["messages"][1]["content"]
    assert assistant.endswith("\\boxed{1200}")
    assert assistant.startswith("Janet sells 9 eggs.")
    assert "####" not in assistant
    assert built["answer"] == answer
    assert built["question"] == "How much did Janet make?"


def test_a_blank_final_answer_is_refused():
    with pytest.raises(ValueError, match="empty final answer"):
        rows.build_gsm8k_row("What is 1 + 1?", "working\n#### $,")


def test_official_splits_must_not_share_a_question():
    train = {"a", "b"}
    test = {"b", "c"}
    assert rows.question_overlap(train, test) == {"b"}
    assert rows.question_overlap(train, {"c"}) == set()


def test_a_split_of_the_wrong_length_is_refused():
    sample = [rows.build_gsm8k_row("q", "work\n#### 1")]
    with pytest.raises(ValueError, match="7473"):
        rows.reject_split_counts("train", sample, rows.GSM8K_TRAIN_ROWS)
