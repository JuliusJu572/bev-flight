"""From-scratch, every-epoch domain randomisation and multi-range training."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .advanced import build_network
from .corpus import open_split
from .experiment import batch, evaluate, load_network, objective
from .runtime import setup, used_mib


def perturb(x: torch.Tensor, *, noisy=False):
    """Augment from update one. Share illumination but vary each exposure.

    Order the auxiliary targets in [batch, view, time] encoder order. A
    fraction of identity samples maintains a clean-image anchor in every phase.
    """
    b, t, v = x.shape[:3]
    common = (b, 1, 1, 1, 1, 1)
    frame = (b, t, v, 1, 1, 1)

    def uniform(shape):
        return torch.rand(shape, device=x.device, dtype=x.dtype)

    on = (uniform(common) > 0.20).to(x.dtype)
    on[0] = 1.0
    drift = torch.linspace(-0.5, 0.5, t, device=x.device).view(1, t, 1, 1, 1, 1)
    contrast = 1.0 + on * ((uniform(common) - 0.5) * 0.205 + (uniform(frame) - 0.5) * 0.018)
    bias = on * (
        (uniform(common) - 0.5) * 0.034
        + (uniform(frame) - 0.5) * 0.006
        + (uniform(common) - 0.5) * 0.018 * drift
    )
    std = on * (0.001 + uniform(frame) * 0.018)
    if noisy:
        # Short adaptation for dimmer, noisy cameras. Keep stochastic exposure
        # and the broad distribution so the input is never a fixed test pair.
        dim = uniform(common) < 0.55
        contrast = torch.where(
            dim, 0.94 + (uniform(common) - 0.5) * 0.072 + (uniform(frame) - 0.5) * 0.009, contrast
        )
        bias = torch.where(
            dim, (uniform(common) - 0.5) * 0.016 + (uniform(frame) - 0.5) * 0.004, bias
        )
        std = torch.where(dim, 0.008 + uniform(frame) * 0.008, std)
    shot = (uniform(frame) < 0.22).to(x.dtype)
    noise = std * torch.randn_like(x) * (1 + shot * (torch.sqrt(2 * x.clamp_min(0.001)) - 1))
    # Small independent white-balance errors, infrequent 8-bit quantisation.
    wb = on * (uniform((b, 1, v, 3, 1, 1)) - 0.5) * 0.004
    image = ((x - 0.45) * contrast + 0.45 + bias + noise + wb).clamp(0, 1)
    image = torch.where((uniform(frame) < 0.20) & (on > 0), torch.round(image * 255) / 255, image)
    params = torch.cat(((contrast - 1) / 0.14, bias / 0.03, std / 0.024), 3)
    return image, params.transpose(1, 2).reshape(-1, 3)


def schedule(data, bs, rng, temporal):
    """Shuffle each source without replacement, then shuffle whole batches."""
    jobs = []
    for i, d in enumerate(data):
        ids = rng.permutation(len(d[0]))
        choices = [2, 3, 3, 3] if d[0].shape[1] == 3 else [2, 3, 3, 3, 4, 5, 6]
        for offset in range(0, len(ids), bs):
            h = int(rng.choice(choices)) if temporal else 1
            jobs.append((i, ids[offset : offset + bs], h))
    rng.shuffle(jobs)
    return jobs


def learning_score(net, root, n=48):
    dev = open_split(root, "dev")
    checks = {
        "clean": evaluate(net, dev, 3, n=n),
        "shift": evaluate(net, dev, 3, shift=True, n=n),
        "near": evaluate(net, open_split(root, "near_dev"), 3, n=n),
        "routes": evaluate(net, open_split(root, "routes_dev"), 3, n=n),
    }
    summary = {
        k: {f: round(vals[f], 6) for f in ("miou", "abs_rel", "delta_1")}
        for k, vals in checks.items()
    }
    score = np.mean([s["miou"] - s["abs_rel"] + 0.25 * s["delta_1"] for s in summary.values()])
    return summary, float(score)


def train(args):
    if min(args.batch, args.threads) <= 0 or min(args.pre_epochs, args.temporal_epochs) < 0:
        raise ValueError("invalid training budget")
    device = setup(args.device, memory_gib=args.memory_gib, threads=args.threads)
    print(f"device={device}, batch={args.batch}", flush=True)
    torch.manual_seed(args.seed)
    models = ["wide", "routes"]
    if args.rollouts:
        models.append("rollouts")
    data = [open_split(args.root, key) for key in models]
    if args.limit:
        data = [tuple(a[: args.limit] for a in d) for d in data]
    net = load_network(args.init) if args.init else build_network(args.arch)
    net.to(device)
    params = sum(p.numel() for p in net.parameters())
    directory = args.out
    directory.mkdir(parents=True, exist_ok=True)
    history = []
    print(f"{args.arch} params={params} clips={sum(len(d[0]) for d in data)}", flush=True)
    start = time.monotonic()

    def save(description, phase, epoch):
        net.encoder.adapter.params = None
        save_file(
            {k: v.detach().cpu() for k, v in net.state_dict().items()},
            str(directory / (description + ".safetensors")),
            metadata={
                "architecture": args.arch,
                "seed": str(args.seed),
                "phase": phase,
                "epoch": str(epoch),
                "dataset": "+".join(models),
            },
        )

    if args.init:
        from safetensors import safe_open

        with safe_open(str(args.init), framework="pt") as handle:
            if handle.metadata()["architecture"] != args.arch:
                raise ValueError("checkpoint architecture mismatch")
    for temporal, epochs in ((False, args.pre_epochs), (True, args.temporal_epochs)):
        if not epochs:
            continue
        phase = "temporal" if temporal else "pre"
        best = -float("inf")
        rng = np.random.default_rng(args.seed + int(temporal))
        torch.manual_seed(args.seed + int(temporal))
        total = epochs * sum((len(d[0]) + args.batch - 1) // args.batch for d in data)
        lr = (0.00035 if temporal else 0.0022) * args.lr_factor
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.006)
        warm = max(1, min(total // 12, 800))

        def multiplier(i, total=total, warm=warm):
            if i < warm:
                return 0.12 + 0.88 * i / warm
            return 0.04 + 0.96 * (1 + np.cos(np.pi * (i - warm) / max(1, total - warm))) * 0.5

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        step = 0
        for epoch in range(1, epochs + 1):
            running = 0.0
            jobs = schedule(data, args.batch, rng, temporal)
            exposure = {str(i): 0 for i in range(1, 7)}
            for src, ids, frames in jobs:
                if args.frames:
                    frames = min(args.frames, data[src][0].shape[1]) if temporal else 1
                if device == "mps" and step % 20 == 0 and used_mib(device) > 1024:
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
                step += 1
                net.train()
                x, p, y, d = batch(data[src], ids, frames, device)
                x, targets = perturb(x, noisy=args.noisy)
                exposure[str(frames)] += len(ids)
                optimizer.zero_grad(set_to_none=True)
                logits, z = net(x, p)
                aux = net.encoder.adapter.params
                predicted = torch.cat((aux[:, :2].tanh(), aux[:, 2:].sigmoid()), 1)
                calibration = F.smooth_l1_loss(predicted, targets, beta=0.12)
                loss = objective(logits, z, y, d) + 0.28 * calibration
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                running += loss.item()
                if step in (1, 10, 50, total) or step % 100 == 0:
                    print(
                        f"{phase} {epoch}/{epochs} step {step}/{total} loss={loss.item():.4f} gpu_MiB={used_mib(device)} elapsed={time.monotonic() - start:.1f}s",
                        flush=True,
                    )
            dev, score = learning_score(
                net.cpu(), args.root, n=8 if args.limit and args.limit < 256 else 64
            )
            net.to(device)
            save(phase + "-last", phase, epoch)
            if score > best:
                best = score
                save(phase + "-best", phase, epoch)
            history.append(
                dict(
                    phase=phase,
                    epoch=epoch,
                    device=device,
                    noisy=args.noisy,
                    source_sizes={key: len(d[0]) for key, d in zip(models, data, strict=True)},
                    params=params,
                    architecture=args.arch,
                    seed=args.seed,
                    batch=args.batch,
                    steps=step,
                    frames=exposure,
                    mean_loss=running / len(jobs),
                    score=score,
                    dev=dev,
                )
            )
            (directory / "curve.json").write_text(
                json.dumps(history, indent=2) + "\n", encoding="utf8"
            )
            print(phase, epoch, dev, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/corpus"))
    parser.add_argument("--out", type=Path, default=Path("runs/range"))
    parser.add_argument(
        "--arch", choices=("range", "range-gate", "range-delta"), default="range-delta"
    )
    parser.add_argument(
        "--frames",
        type=int,
        choices=(2, 3, 4, 5, 6),
        default=3,
        help="fixed window, capped at available history",
    )
    parser.add_argument(
        "--mixed-frames",
        dest="frames",
        action="store_const",
        const=None,
        help="sample 2–6 frames per mini-batch",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--memory-gib", type=float, default=3.0)
    parser.add_argument("--pre-epochs", type=int, default=1)
    parser.add_argument("--temporal-epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=718)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument("--rollouts", action="store_true")
    parser.add_argument("--lr-factor", type=float, default=1.0)
    parser.add_argument(
        "--limit", type=int, help="short local smoke test, first N clips of each source"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smoke-test the bundled model on 32 temporary clips, then remove temporary data",
    )
    args = parser.parse_args()
    if not args.quick:
        train(args)
        return
    if args.arch != "range-delta" or args.rollouts or args.limit or args.frames != 3:
        parser.error("--quick expects the default architecture and three-frame sampling")
    from .corpus import prepare
    from .portable import ASSETS

    if args.out == Path("runs/range"):
        args.out = Path("runs/quick")
    args.out.mkdir(parents=True, exist_ok=True)
    args.init = args.init or ASSETS / "temporal.safetensors"
    args.limit = 16
    args.pre_epochs, args.temporal_epochs = 0, 1
    with TemporaryDirectory(dir=args.out, prefix="clips-") as scratch:
        args.root = Path(scratch)
        for split in ("wide", "routes", "dev", "near_dev", "routes_dev"):
            prepare(args.root, split, workers=1, limit=16 if split in ("wide", "routes") else 8)
        train(args)


if __name__ == "__main__":
    main()
