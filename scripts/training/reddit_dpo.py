"""Compare a Reddit LoRA factor DPO edit against an unedited seed."""

import argparse
import json
from pathlib import Path

from halo.entrypoints.reddit_dpo import SUPPORTED_DEVICES, run_experiment
from halo.trainers.lora_edit import GD_LR


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="New directory for adapters and results")
    parser.add_argument("--merged-shared", type=Path, required=True)
    parser.add_argument("--seed-adapter", type=Path, required=True)
    parser.add_argument("--factor-adapter", type=Path, help="Evaluate this saved edit instead of training")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--skywork-url")
    mode.add_argument("--prepare-only", action="store_true", help="Save predictions without scoring")
    parser.add_argument("--score-from", type=Path, help="Score saved summaries and log-probs without a model")
    parser.add_argument("--device", choices=SUPPORTED_DEVICES, default="cpu")
    parser.add_argument("--factor-lr", type=float, default=GD_LR)
    parser.add_argument("--beta", type=float, default=1.0)
    print(json.dumps(run_experiment(**vars(parser.parse_args(argv)))))


if __name__ == "__main__":
    main()
