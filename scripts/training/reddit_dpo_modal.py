"""Launch the Reddit DPO runner on one Modal GPU, or probe Skywork from a Modal CPU container."""

from __future__ import annotations

import asyncio
import math
import os
import subprocess
import sys
import uuid
from pathlib import Path

import modal

from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.reward_model import ServedRewardModel
from halo.rewards.terms import RewardModelTerm

APP_NAME = "halo-reddit-dpo"
VOLUME_NAME = "reddit-cpu-artifacts"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
_HERE = Path(__file__).resolve()
REPO = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
ARTIFACTS = Path("/artifacts")
SKYWORK_MODEL = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(REPO, remote_path="/workspace", ignore=[".git", ".venv", "__pycache__"])
)


def _require_artifacts() -> None:
    missing = [
        path
        for path in (
            ARTIFACTS / "merged-shared" / "config.json",
            ARTIFACTS / "seed-adapter" / "adapter_config.json",
            ARTIFACTS / "private-splits" / "manifest.json",
        )
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing " + ", ".join(str(path) for path in missing))


@app.function(image=image, volumes={str(ARTIFACTS): volume}, timeout=10 * 60)
def probe_skywork(skywork_url: str) -> dict[str, float]:
    """Score two synthetic summaries. Raises unless both logits are finite."""
    samples = samples_from_completions(
        [[{"role": "user", "content": "Summarize: a cat sat."}]] * 2,
        ["A cat sat.", "A dog ran."],
    )
    scorer = ServedRewardModel(RewardModelTerm(name="skywork", model=SKYWORK_MODEL, url=skywork_url))

    async def _score():
        try:
            return await scorer.score(samples)
        finally:
            await scorer.aclose()

    results = asyncio.run(_score())
    scores = [result.score for result in results]
    if len(scores) != 2 or any(score is None or not math.isfinite(score) for score in scores):
        raise RuntimeError("Skywork probe did not return two finite scores")
    return {"first": float(scores[0]), "second": float(scores[1])}


@app.function(
    image=image,
    gpu="H100",
    volumes={str(ARTIFACTS): volume},
    timeout=4 * 3600,
    retries=0,
)
def train(skywork_url: str, run_id: str) -> dict:
    """Run the Reddit factor job on one GPU and commit the work directory to the volume."""
    _require_artifacts()
    work_dir = ARTIFACTS / "runs" / f"reddit-dpo-factor-{run_id}"
    command = [
        sys.executable,
        "/workspace/scripts/training/reddit_dpo.py",
        "--data-dir",
        str(ARTIFACTS / "private-splits"),
        "--work-dir",
        str(work_dir),
        "--merged-shared",
        str(ARTIFACTS / "merged-shared"),
        "--seed-adapter",
        str(ARTIFACTS / "seed-adapter"),
        "--skywork-url",
        skywork_url,
        "--device",
        "cuda",
    ]
    completed = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"reddit_dpo exited {completed.returncode}")
    report = work_dir / "report.json"
    if not report.is_file():
        raise FileNotFoundError(f"missing {report}")
    return {"work_dir": str(work_dir), "report": report.read_text()}


@app.local_entrypoint()
def main(skywork_url: str = "", probe_only: bool = False, run_id: str = "") -> None:
    url = skywork_url or os.environ.get("SKYWORK_URL", "")
    if not url:
        raise SystemExit("pass --skywork-url or set SKYWORK_URL to the Skywork server root")
    print(probe_skywork.remote(url))
    if probe_only:
        return
    result = train.remote(url, run_id or uuid.uuid4().hex[:8])
    print(result["work_dir"])
