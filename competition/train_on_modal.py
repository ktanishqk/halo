"""Train three Qwen3-0.6B GSM8K LoRA seeds on one Modal H100 and score the official test.

This file is the launch used to produce the adapters. The judged commands are ``halo launch`` and
``scripts/competition/eval_gsm8k.py`` inside the Halo image. Stop before the next seed when the
wall clock on this H100 would put the job past about $28 at $4.29/hour.
"""

import json
import logging
import os
import subprocess
import time
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

# Modal's published H100 rate on 2026-12-11. Host memory is extra and small beside this.
_H100_USD_PER_HOUR = 4.29
_STOP_USD = 28.0
_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
_REPO = "https://github.com/ktanishqk/halo.git"
_BRANCH = "work"
_DATASET_NAME = "gsm8k-halo-competition"
_ADAPTER_PREFIX = "qwen3-0.6b-gsm8k-lora-seed"
_SEEDS = (0, 1, 2)

app = modal.App("halo-gsm8k-ft-hf")

image = (
    modal.Image.from_registry(_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

volume = modal.Volume.from_name("halo-gsm8k", create_if_missing=True, version=2)


def _hf_token() -> str | None:
    """Token from the environment or the local Hugging Face CLI file. Never logged."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and token.strip():
        return token.strip()
    for path in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return None


def _secrets() -> list[modal.Secret]:
    token = _hf_token()
    if token:
        return [modal.Secret.from_dict({"HF_TOKEN": token, "HUGGING_FACE_HUB_TOKEN": token})]
    return [modal.Secret.from_name("huggingface-secret")]


@app.function(
    image=image,
    gpu="H100",
    memory=32768,
    timeout=5 * 3600,
    volumes={"/mnt/halo": volume},
    secrets=_secrets(),
)
def train_and_score() -> dict:
    """Publish the dataset, run one training step, score the base, then seeds 0, 1 and 2 until the cap."""
    from huggingface_hub import HfApi, whoami  # noqa: PLC0415

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = time.monotonic()

    def spent() -> float:
        return (time.monotonic() - started) / 3600 * _H100_USD_PER_HOUR

    for subdir in ("hf", "hf/datasets", "tmp"):
        Path("/mnt/halo", subdir).mkdir(parents=True, exist_ok=True)

    checkout = Path("/opt/halo-work")
    if checkout.exists():
        subprocess.check_call(["rm", "-rf", str(checkout)])
    subprocess.check_call(["git", "clone", "--branch", _BRANCH, "--depth", "1", _REPO, str(checkout)])

    user = whoami()["name"]
    dataset_id = f"{user}/{_DATASET_NAME}"
    logger.info("hub_user=%s dataset=%s spent_usd=%.2f", user, dataset_id, spent())

    subprocess.check_call(
        ["python", "scripts/competition/build_gsm8k.py", "--repo", dataset_id],
        cwd=checkout,
    )
    volume.commit()

    smoke_dir = Path("/mnt/halo/gsm8k-smoke")
    smoke = [
        "halo",
        "launch",
        "sft",
        "examples/sft/qwen3/qwen3-0.6b-gsm8k-lora.yaml",
        "--report_to=none",
        "--seed=0",
        "--max_steps=1",
        f"--output_dir={smoke_dir}",
        f"--dataset={dataset_id}@train",
    ]
    logger.info("%s", " ".join(smoke))
    smoke_log = Path("/mnt/halo/gsm8k-smoke.log")
    with smoke_log.open("w", encoding="utf-8") as log:
        smoke_proc = subprocess.Popen(
            smoke,
            cwd=checkout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert smoke_proc.stdout is not None
        for line in smoke_proc.stdout:
            logger.info("%s", line.rstrip())
            log.write(line)
        smoke_return = smoke_proc.wait()
    if smoke_return != 0:
        results_smoke = {
            "dataset": dataset_id,
            "hub_user": user,
            "base": None,
            "seeds": [],
            "stopped": f"one-step smoke exited {smoke_return}",
            "spent_usd_estimate": round(spent(), 2),
        }
        Path("/mnt/halo/gsm8k-results.json").write_text(json.dumps(results_smoke, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        logger.info("%s", json.dumps(results_smoke))
        return results_smoke

    api = HfApi()
    results: dict = {"dataset": dataset_id, "hub_user": user, "base": None, "seeds": [], "stopped": None}

    def score(adapter: str | None, seed: int, label: str) -> dict:
        out = Path(f"/mnt/halo/gsm8k-eval-{label}.json")
        command = [
            "python",
            "scripts/competition/eval_gsm8k.py",
            "--dataset",
            dataset_id,
            "--split",
            "test",
            "--seed",
            str(seed),
            "--output",
            str(out),
        ]
        if adapter:
            command.extend(["--adapter", adapter])
        subprocess.check_call(command, cwd=checkout)
        return json.loads(out.read_text(encoding="utf-8"))

    results["base"] = score(None, 0, "base-seed0")
    logger.info("base %s spent_usd=%.2f", results["base"], spent())
    volume.commit()

    seed_hours: list[float] = []
    for seed in _SEEDS:
        remaining = len(_SEEDS) - len(seed_hours)
        if seed_hours and spent() + seed_hours[-1] * remaining > _STOP_USD:
            results["stopped"] = (
                f"seed {seed} not started: {spent():.2f} usd so far, last seed {seed_hours[-1]:.2f} h, "
                f"projected above {_STOP_USD:.0f} usd"
            )
            logger.info("%s", results["stopped"])
            break
        seed_started = time.monotonic()
        output_dir = Path(f"/mnt/halo/gsm8k-sft-seed{seed}")
        log_path = Path(f"/mnt/halo/gsm8k-sft-seed{seed}.log")
        command = [
            "halo",
            "launch",
            "sft",
            "examples/sft/qwen3/qwen3-0.6b-gsm8k-lora.yaml",
            "--report_to=none",
            f"--seed={seed}",
            f"--output_dir={output_dir}",
            f"--dataset={dataset_id}@train",
        ]
        logger.info("%s", " ".join(command))
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                command,
                cwd=checkout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                logger.info("%s", line.rstrip())
                log.write(line)
            returncode = proc.wait()
        if returncode != 0:
            results["stopped"] = f"seed {seed} train exited {returncode}"
            logger.info("%s", results["stopped"])
            volume.commit()
            break
        scored = score(str(output_dir), seed, f"seed{seed}")
        repo_id = f"{user}/{_ADAPTER_PREFIX}{seed}"
        accuracy = scored["accuracy"]
        correct = scored["correct"]
        total = scored["n"]
        card = (
            "These files are for the White Circle Halo Competition.\n\n"
            f"LoRA rank 64, alpha 128, on Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca. "
            f"Halo SFT, one epoch, seed {seed}, train split {dataset_id}@train. "
            "The license is Apache-2.0, the license of the base model.\n\n"
            f"Greedy accuracy on the {dataset_id} test split at seed {seed}: {correct}/{total} = {accuracy}.\n"
        )
        (output_dir / "README.md").write_text(card, encoding="utf-8")
        api.create_repo(repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(folder_path=str(output_dir), repo_id=repo_id, repo_type="model")
        scored["hub_id"] = repo_id
        results["seeds"].append(scored)
        seed_hours.append((time.monotonic() - seed_started) / 3600)
        logger.info("seed %s %s spent_usd=%.2f", seed, scored, spent())
        volume.commit()

    results["spent_usd_estimate"] = round(spent(), 2)
    Path("/mnt/halo/gsm8k-results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    logger.info("%s", json.dumps(results))
    return results


@app.local_entrypoint()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    outcome = train_and_score.remote()
    logger.info("%s", outcome)
