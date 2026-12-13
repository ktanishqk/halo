"""Publish a GSM8K train/test dataset whose train split is the official train split only.

The Hub card states that the files are for the White Circle Halo Competition. The official test
split is written as ``test`` and is not concatenated into ``train``.
"""

import argparse

from datasets import Dataset, DatasetDict, load_dataset
from gsm8k_rows import (
    GSM8K_MAIN_REVISION,
    GSM8K_TEST_ROWS,
    GSM8K_TRAIN_ROWS,
    build_gsm8k_row,
    question_overlap,
    reject_split_counts,
)
from huggingface_hub import HfApi

_SOURCE = "openai/gsm8k"
_CARD = """---
license: mit
language:
- en
task_categories:
- question-answering
pretty_name: GSM8K for the White Circle Halo Competition
size_categories:
- 1K<n<10K
source_datasets:
- openai/gsm8k
---

# GSM8K for the White Circle Halo Competition

These files are for the White Circle Halo Competition.

The rows come from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), config `main`,
revision `{revision}`, under the MIT license.
The train split is that release's train split, {train_rows} rows.
The test split is that release's test split, {test_rows} rows.
Load training with the `@train` suffix so the official test stays in the test split.

Each row keeps the original `question` and `answer`.
`answer` is the worked solution and ends in a `####` line.
`messages` is a user turn with the question and an assistant turn.
The assistant turn's last line is `\\boxed{{n}}`.
`n` is the text after `####` with commas and `$` removed.
Halo's accuracy reward compares the last box to that string.

The solutions are the human ones shipped in openai/gsm8k. No model generated them.
"""


def _load_split(split: str) -> list[dict]:
    loaded = load_dataset(
        _SOURCE,
        "main",
        split=split,
        revision=GSM8K_MAIN_REVISION,
    )
    rows = [build_gsm8k_row(row["question"], row["answer"]) for row in loaded]
    expected = GSM8K_TRAIN_ROWS if split == "train" else GSM8K_TEST_ROWS
    reject_split_counts(split, rows, expected)
    return rows


def build_dataset() -> DatasetDict:
    """Official train and official test, mapped separately, refused if a question is in both."""
    train_rows = _load_split("train")
    test_rows = _load_split("test")
    overlap = question_overlap(
        {row["question"] for row in train_rows},
        {row["question"] for row in test_rows},
    )
    if overlap:
        raise ValueError(f"{len(overlap)} official test questions are also in the train split.")
    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(test_rows),
        }
    )


def publish(repo_id: str, dataset: DatasetDict) -> None:
    """Public dataset repo plus the competition card. Requires a Hub token in the environment."""
    dataset.push_to_hub(repo_id, private=False)
    card = _CARD.format(
        revision=GSM8K_MAIN_REVISION,
        train_rows=GSM8K_TRAIN_ROWS,
        test_rows=GSM8K_TEST_ROWS,
    )
    HfApi().upload_file(
        path_or_fileobj=card.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Card: files are for the White Circle Halo Competition",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=None, help="Hub dataset id, org/name, published public.")
    parser.add_argument("--save-dir", default=None, help="Write a save_to_disk directory and do not upload.")
    args = parser.parse_args()
    if args.repo is None and args.save_dir is None:
        raise SystemExit("Pass --repo to publish, or --save-dir to write locally.")
    dataset = build_dataset()
    print(f"built train={len(dataset['train'])} test={len(dataset['test'])}", flush=True)
    if args.save_dir is not None:
        dataset.save_to_disk(args.save_dir)
        print(f"saved {args.save_dir}", flush=True)
    if args.repo is not None:
        publish(args.repo, dataset)
        print(f"published {args.repo}", flush=True)


if __name__ == "__main__":
    main()
