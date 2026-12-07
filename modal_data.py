import os
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

ROOT = Path(__file__).parent

app = modal.App("world-model-data")
volume = modal.Volume.from_name("coinrun-data")

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12.1", "numpy", "pillow")
    .add_local_dir(ROOT / "wm", "/root/wm")
    .add_local_dir(ROOT / "train", "/root/train")
    .add_local_dir(ROOT / "scripts", "/root/scripts")
)

collect_image = (
    modal.Image.from_registry("python:3.10-slim")
    .apt_install("libglib2.0-0")
    .pip_install("procgen", "numpy<2")
    .add_local_dir(ROOT / "scripts", "/root/scripts")
)


def run(cmd):
    import subprocess

    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/root", check=True)


@app.function(image=collect_image, cpu=8, memory=16384, volumes={"/vol": volume}, timeout=2 * 3600)
def collect_chunk(seed: int, offset: int, frames: int):
    run(["python", "scripts/collect.py", "--frames", str(frames), "--seed", str(seed),
         "--shard-offset", str(offset), "--out", f"/vol/raw/s{seed}"])
    volume.commit()


@app.function(image=gpu_image, gpu="L40S", volumes={"/vol": volume}, timeout=2 * 3600)
def tokenize_chunk(seed: int, out: str):
    import glob
    import shutil

    volume.reload()
    run(["python", "-m", "scripts.pretokenize", "--data", f"/vol/raw/s{seed}", "--out", "/tmp/tokens",
         "--tokenizer", "/vol/checkpoints/tokenizer.pt", "--lam", "/vol/checkpoints/lam.pt", "--batch", "64"])
    os.makedirs(out, exist_ok=True)
    files = [f for p in ("tokens_", "latent_", "actions_") for f in glob.glob(f"/tmp/tokens/{p}*.npy")]
    for f in files:
        shutil.copy(f, os.path.join(out, os.path.basename(f)))
    shutil.rmtree(f"/vol/raw/s{seed}")
    volume.commit()
    return len(files)


@app.local_entrypoint()
def extra_data(seeds: str = "1,2,3", frames: int = 1_000_000, out: str = "/vol/tokens"):
    seeds = [int(s) for s in seeds.split(",")]
    offsets = [32 * s for s in seeds]
    list(collect_chunk.starmap([(s, o, frames) for s, o in zip(seeds, offsets)]))
    print("collected:", seeds, flush=True)
    counts = list(tokenize_chunk.starmap([(s, out) for s in seeds]))
    print("tokenized:", dict(zip(seeds, counts)), "files written to", out, flush=True)
