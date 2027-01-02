"""Fine-tune small Zürich heads with class balance and optional depth encoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from train_urban import build_columns, column_loss, read, train, view_loss

from bevflight.vision.runtime import setup
from bevflight.vision.transfer import SOURCES, AdaptedView, PyramidView
from bevflight.vision.urban_model import ColumnNet, ViewNet


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clips", type=Path, default=Path("runs/clips"))
    cli.add_argument("--root", type=Path, default=Path("runs/urban"))
    cli.add_argument("--init", type=Path, default=Path("examples/zurich"))
    cli.add_argument(
        "--scale", type=int, choices=(4, 6, 8), default=4, help="token grid H=2*scale, W=3*scale"
    )
    cli.add_argument("--pyramid", action="store_true")
    cli.add_argument(
        "--encoder", type=Path, help="Verified Depth Anything V2 Small, Base or Large checkpoint"
    )
    cli.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    cli.add_argument("--memory-gib", type=float, default=3.0)
    cli.add_argument("--view-steps", type=int, default=650)
    cli.add_argument("--column-steps", type=int, default=800)
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--seed", type=int, default=5807)
    cli.add_argument("--out", type=Path, default=Path("runs/tuned"))
    a = cli.parse_args()
    if a.out.resolve() == a.init.resolve() or min(a.batch, a.view_steps, a.column_steps) < 1:
        cli.error("use a separate output directory and positive batch/steps")
    a.out.mkdir(parents=True, exist_ok=True)
    device = setup(a.device, memory_gib=a.memory_gib)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    index, images = read(a.clips)
    info = dict(
        seed=a.seed,
        mesh=images.mesh,
        surround=images.surround,
        device=device,
        torch=torch.__version__,
        mps_limit_gib=a.memory_gib,
        tiles=sorted({f["tile"] for f in index["frames"]}),
        scale=a.scale,
        pyramid=a.pyramid,
        pairs=len(images),
        clips_per_tile=index["clips_per_tile"],
        render_seed=index["seed"],
    )
    if a.pyramid and not a.encoder:
        cli.error("pyramid requires an encoder")
    view = (
        (PyramidView if a.pyramid else AdaptedView)(a.encoder, a.scale) if a.encoder else ViewNet()
    )
    missing, extra = view.load_state_dict(
        load_file(str(a.init / "view.safetensors")), strict=False
    )
    if extra or any(
        not k.startswith(("taps.", "fusion.", "encoder.", "geometry.", "detail.")) for k in missing
    ):
        raise ValueError("incomplete warm start")
    if a.encoder:
        source, revision, digest = SOURCES[view.encoder.size]
        info.update(
            source=source,
            revision=revision,
            sha256=digest,
            lora_parameters=sum(p.numel() for p in view.encoder.parameters()),
            frozen_buffer_elements=sum(p.numel() for p in view.encoder.buffers()),
        )
        print(
            "Tuning",
            info["lora_parameters"],
            "low-rank parameters in addition to the small heads",
            flush=True,
        )
    counts = images.counts()
    info["view"] = train(
        "view",
        view,
        images,
        view_loss,
        a.view_steps,
        a.batch,
        rng,
        device,
        a.out,
        counts=counts,
        lr=0.0009,
    )
    columns = build_columns(view, images, a.root, device, False)
    del images, view
    counts = np.stack([np.bincount(row[-1][0].astype(int), minlength=6) for row in columns])
    head = ColumnNet()
    head.load_state_dict(load_file(str(a.init / "columns.safetensors")))
    info["columns"] = train(
        "columns",
        head,
        columns,
        column_loss,
        a.column_steps,
        a.batch,
        rng,
        device,
        a.out,
        counts=counts,
        lr=0.00085,
    )
    (a.out / "training.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
