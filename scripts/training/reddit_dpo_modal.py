"""Launch the Reddit DPO runner on one Modal GPU, or probe Skywork from a Modal CPU container."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path

import modal

if not modal.is_local():
    from halo.rewards.reddit import WrittenPost, score_posts

APP_NAME = "halo-reddit-dpo"
VOLUME_NAME = "reddit-cpu-artifacts"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
_HERE = Path(__file__).resolve()
REPO = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
ARTIFACTS = Path("/artifacts")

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


@app.function(image=image, timeout=600, retries=0)
def probe_skywork(skywork_url: str) -> dict[str, float]:
    """Score both arms on a synthetic post before reserving the GPU."""
    scores = score_posts(
        "fresh",
        [{"post_id": "probe", "worker": "KZL"}],
        summaries={"probe": WrittenPost("Summarize: a cat sat.", "A cat sat.", "A dog ran.")},
        skywork_url=skywork_url,
    )
    if not scores:
        raise RuntimeError("Skywork probe did not return two finite scores")
    return {"first": scores["probe"].factor, "second": scores["probe"].seed}


def _run(work_dir: Path, *args: str) -> None:
    _require_artifacts()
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
        *args,
    ]
    completed = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"reddit_dpo exited {completed.returncode}")


def _report(work_dir: Path) -> dict:
    return {"work_dir": str(work_dir), "report": (work_dir / "report.json").read_text()}


@app.function(image=image, gpu="H100", volumes={str(ARTIFACTS): volume}, timeout=4 * 3600, retries=0)
def train(skywork_url: str, run_id: str) -> dict:
    """Train and score the factor edit."""
    work_dir = ARTIFACTS / "runs" / f"reddit-dpo-factor-{run_id}"
    _run(work_dir, "--device", "cuda", "--skywork-url", skywork_url)
    return _report(work_dir)


@app.function(
    image=image,
    gpu="H100",
    cpu=(2, 4),
    memory=(8192, 32768),
    volumes={str(ARTIFACTS): volume},
    timeout=75 * 60,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def evaluate(factor_adapter: str, run_id: str) -> str:
    """Commit both arms' predictions before releasing the GPU."""
    source = ARTIFACTS / factor_adapter.lstrip("/")
    if not (source / "adapter_config.json").is_file():
        raise FileNotFoundError("Missing factor adapter config")
    work_dir = ARTIFACTS / "runs" / f"reddit-dpo-eval-{run_id}"
    _run(work_dir, "--device", "cuda", "--factor-adapter", str(source), "--prepare-only")
    return str(work_dir.relative_to(ARTIFACTS))


@app.function(
    image=image, cpu=(1, 2), memory=(4096, 16384), volumes={str(ARTIFACTS): volume}, timeout=2 * 3600, retries=0
)
def score(skywork_url: str, score_from: str, run_id: str) -> dict:
    """Score committed predictions on CPU in a new directory."""
    volume.reload()
    work_dir = ARTIFACTS / "runs" / f"reddit-dpo-scores-{run_id}"
    _run(work_dir, "--score-from", str(ARTIFACTS / score_from.lstrip("/")), "--skywork-url", skywork_url)
    return _report(work_dir)


@app.local_entrypoint()
def main(
    skywork_url: str = "", probe_only: bool = False, run_id: str = "", factor_adapter: str = "", score_from: str = ""
) -> None:
    url = skywork_url or os.environ.get("SKYWORK_URL", "")
    if not url:
        raise SystemExit("pass --skywork-url or set SKYWORK_URL to the Skywork server root")
    if factor_adapter and score_from:
        raise SystemExit("choose --factor-adapter or --score-from")
    print(probe_skywork.remote(url))
    if probe_only:
        return
    run_id = run_id or uuid.uuid4().hex[:8]
    if factor_adapter:
        score_from = evaluate.remote(factor_adapter, run_id)
        print(score_from, flush=True)
    result = score.remote(url, score_from, run_id) if score_from else train.remote(url, run_id)
    print(result["work_dir"])
    print(result["report"])
