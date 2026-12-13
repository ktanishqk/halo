"""Map one openai/gsm8k row into the conversation Halo SFT trains and the accuracy reward grades."""

from collections.abc import Mapping

# The official main-split sizes at openai/gsm8k revision 740312add88f781978c0658806c59bc2815b9866.
GSM8K_MAIN_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_TRAIN_ROWS = 7473
GSM8K_TEST_ROWS = 1319


def gsm8k_final_answer(answer: str) -> str:
    """The text after the last ``####``, with ``,`` and ``$`` removed.

    Same split and the same two characters as ``accuracy_reward`` in ``halo/rewards/graders/verifiable.py``.
    An empty result is not a usable target: that grader scores a missing box as 0.
    """
    text = str(answer)
    if "####" in text:
        text = text.rsplit("####", 1)[-1]
    return text.strip().replace(",", "").replace("$", "")


def build_gsm8k_row(question: str, answer: str) -> dict[str, str | list[dict[str, str]]]:
    """One train or eval row: the source fields, plus a user turn and an assistant turn ending in ``\\boxed{n}``."""
    question_text = str(question).strip()
    if not question_text:
        raise ValueError("GSM8K row has an empty question.")
    gold = gsm8k_final_answer(answer)
    if not gold:
        raise ValueError("GSM8K row has an empty final answer after ####.")
    source = str(answer)
    rationale = source.rsplit("####", 1)[0].strip() if "####" in source else ""
    assistant = f"{rationale}\n\\boxed{{{gold}}}" if rationale else f"\\boxed{{{gold}}}"
    return {
        "question": question_text,
        "answer": source,
        "messages": [
            {"role": "user", "content": question_text},
            {"role": "assistant", "content": assistant},
        ],
    }


def question_overlap(train_questions: set[str], test_questions: set[str]) -> set[str]:
    """Questions present in both splits. Empty when the official test is not in the train file."""
    return train_questions & test_questions


def reject_split_counts(split: str, rows: list[Mapping], expected: int) -> None:
    """Raise when a split is the wrong length or repeats a question."""
    questions = [str(row["question"]) for row in rows]
    if len(rows) != expected:
        raise ValueError(f"GSM8K {split} split has {len(rows)} rows, expected {expected}.")
    if len(set(questions)) != len(questions):
        raise ValueError(f"GSM8K {split} split repeats a question.")
