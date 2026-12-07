import shlex
from pathlib import Path

import modal

ROOT = Path(__file__).parent

app = modal.App("world-model-dynamics")
volume = modal.Volume.from_name("coinrun-data")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12.1", "numpy", "pillow")
    .add_local_dir(ROOT / "wm", "/root/wm")
    .add_local_dir(ROOT / "train", "/root/train")
)


@app.function(image=image, gpu="H100", volumes={"/vol": volume}, timeout=24 * 3600)
def train(argv: list[str]):
    import os
    import sys

    os.chdir("/root")
    sys.path.insert(0, "/root")
    import torch

    from train.train_dynamics import main, parse_args

    print(f"gpu {torch.cuda.get_device_name(0)} | torch {torch.__version__}", flush=True)
    args = parse_args(["--root", "/vol/runs", *argv])
    main(args, on_save=volume.commit)
    volume.commit()


@app.local_entrypoint()
def launch(args: str = "", gpu: str = "H100"):
    call = train.with_options(gpu=gpu).spawn(shlex.split(args))
    print(f"spawned training call {call.object_id}", flush=True)
