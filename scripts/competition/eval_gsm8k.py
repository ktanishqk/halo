"""Score greedy GSM8K answers with Halo's accuracy reward.

One command, one model. Omit ``--adapter`` for the base checkpoint. Pass it for a LoRA.
The decode is greedy, so the seed does not change the tokens. The three seeds of a submission
are three trained adapters, each scored by its own run of this command.
"""

import argparse
import json

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.rewards.graders.verifiable import accuracy_reward

_BASE_MODEL = "Qwen/Qwen3-0.6B"
_BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def render_prompt(tokenizer, question: str) -> str:
    """Generation prompt whose closed think block matches the chat template's trained reply prefix.

    Qwen3 writes ``<think>\\n\\n</think>\\n\\n`` on the last assistant turn during training, and writes
    the same text before a new reply only when ``enable_thinking`` is false.
    """
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_policy(model_id: str, revision: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def generate_completions(tokenizer, model, questions: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    """Greedy completions, one per question, new tokens only."""
    completions: list[str] = []
    for start in range(0, len(questions), batch_size):
        batch = questions[start : start + batch_size]
        prompts = [render_prompt(tokenizer, question) for question in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        encoded.pop("token_type_ids", None)
        encoded = encoded.to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_width = encoded["input_ids"].shape[1]
        for row in output:
            text = tokenizer.decode(row[prompt_width:], skip_special_tokens=True)
            completions.append(text)
        done = min(start + batch_size, len(questions))
        print(f"generated {done}/{len(questions)}", flush=True)
    return completions


def score_split(completions: list[str], answers: list[str]) -> dict[str, float | int]:
    """Fraction of rows whose last box matches the ``####`` answer under ``accuracy_reward``."""
    rewards = accuracy_reward(completions, answers)
    correct = int(sum(rewards))
    total = len(rewards)
    return {"n": total, "correct": correct, "accuracy": correct / total if total else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=_BASE_MODEL)
    parser.add_argument("--revision", default=_BASE_REVISION)
    parser.add_argument("--adapter", default=None, help="Public LoRA repo or a local adapter directory.")
    parser.add_argument("--dataset", required=True, help="Hub dataset id with a test split.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--output", default=None, help="JSON path. Write it outside the repository tree.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise SystemExit("--batch-size and --max-new-tokens must be positive.")

    torch.manual_seed(args.seed)
    rows = load_dataset(args.dataset, split=args.split)
    questions = list(rows["question"])
    answers = list(rows["answer"])
    tokenizer, model = load_policy(args.model, args.revision, args.adapter)
    completions = generate_completions(tokenizer, model, questions, args.batch_size, args.max_new_tokens)
    result = score_split(completions, answers)
    result.update(
        {
            "seed": args.seed,
            "model": args.model,
            "revision": args.revision,
            "adapter": args.adapter,
            "dataset": args.dataset,
            "split": args.split,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
        }
    )
    line = json.dumps(result)
    print(line, flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(line + "\n")


if __name__ == "__main__":
    main()
