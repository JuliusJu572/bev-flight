"""Fine tune a small, attention-based square student for named surfaces.

Two pixels on a distant pool matter for flying, even when background
dominates the frame. First sample a class, then an area, then a frame,
then a crop containing at least one labelled pixel. Reserve two of every
eight draws for ordinary distractors. The retained teacher is a compact
student. Its original backbone was trained on these same 16 tiles.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from name_model import criterion
from safetensors.torch import load_file
from square_model import Square
from torch import nn
from torch.nn import functional as F
from train_surface_names import (
    BATCH,
    CALIBRATION,
    CROP,
    FIT,
    KIT,
    SEED,
    STEPS,
    block,
    camera,
    check,
    digest,
    evaluate,
    export,
    folder,
    history,
    read,
    sample,
    save,
    setup,
    shard,
    sources,
    used_mib,
    validate_data,
    write,
)

MODE = "targeted"
SOURCE = KIT / "paired/square-pupil/head.safetensors"
EPOCHS = 12


class Expert(Square):
    def __init__(self):
        super().__init__("pupil")
        self.load_state_dict(load_file(str(SOURCE)))
        # Preserve the existing water logit as the initial location signal.
        # Train the three conditional labels as a partition of its mass.
        self.category = nn.Conv2d(40, 3, 1)
        nn.init.zeros_(self.category.bias)
        self.register_buffer("temp", torch.ones(2))

    def forward(self, x, rgb):
        photo = self.camera(rgb)
        geom = self.geom(x)
        fine = self.fine(torch.cat([geom, photo], 1))
        mid = self.halfres(fine)
        low = self.lower(mid)
        z = F.avg_pool2d(low, 2)
        tokens = z.flatten(2).transpose(1, 2)
        delta = (self.attention(tokens) - tokens).transpose(1, 2).reshape_as(z)
        features = self.context(low + self.up(delta))
        decoded = self.decode(torch.cat((mid, self.up(features)), 1))
        high = self.head[:-1](torch.cat([photo, geom, fine, self.up(decoded)], 1))
        logits = self.head[-1](high)[:, :7] + 0.28 * torch.log(0.001 + x[:, 1:8])
        neg = torch.cat((logits[:, :3], logits[:, 4:]), 1)
        water = (logits[:, 3:4] - torch.logsumexp(neg, 1, keepdim=True)) / self.temp[0]
        conditional = self.category(high) / self.temp[1]
        logit = torch.cat([torch.zeros_like(water), water + conditional.log_softmax(1)], 1)
        return logit, water


def index(root):
    by = {i: [] for i in range(4)}
    info = {}
    for key in FIT:
        for focus in (False, True):
            _, _, names = shard(root, key, focus)
            counts = np.array([(names == i).sum((1, 2)) for i in range(4)])
            for i in range(4):
                threshold = (0, 40, 25, 5)[i]
                possible = np.flatnonzero(counts[i] >= threshold)
                if len(possible) < 2:
                    continue
                # Cap influence of wide expanses while preferring usable views.
                w = np.sqrt(np.minimum(counts[i, possible], 900.0))
                by[i].append((key, focus, possible, w / w.sum()))
            info[key + "-" + str(int(focus))] = counts.sum(1).tolist()
    if any(not x for x in by.values()):
        raise ValueError("no positive tiles")
    return by, info


def batches(root, by, rng, smoke):
    n = 1 if smoke else STEPS
    for _ in range(n):
        crops = []
        for i in (0, 1, 2, 3, 0, 1, 2, 3):
            options = by[i]
            k, b, ids, weight = options[rng.integers(len(options))]
            src = shard(root, k, b)
            j = int(rng.choice(ids, p=weight))
            if i:
                mask = src[2][j]
                items = np.flatnonzero(mask == i)
                y, x = divmod(rng.choice(items), mask.shape[1])

                # The target can be off-centre or touch the edge.
                def origin(v):
                    return int(rng.integers(max(v - CROP + 1, 0), min(v, 96 - CROP) + 1))

                u, v = origin(y), origin(x)
            else:
                u, v = rng.integers(0, 97 - CROP, size=2)
            line = sample(src, j, u, v, rng.integers(2))
            crops.append(tuple(a.copy() for a in line))
            del src
        yield block(crops)


def train(a):
    root = a.storage
    counts = None if a.smoke else validate_data(root)
    dev = setup(a.device, threads=1, memory_gib=a.memory_gib)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    by, bins = index(root)
    net = Expert().to(dev, memory_format=torch.channels_last)
    size = sum(p.numel() for p in net.parameters())
    weight = torch.tensor([1.0, 1.6, 1.2, 3.4], device=dev)
    opt = torch.optim.AdamW(
        [
            {
                "params": [
                    p for name, p in net.named_parameters() if not name.startswith("category.")
                ]
            },
            {"params": net.category.parameters()},
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.00044, 0.0032], epochs=EPOCHS, steps_per_epoch=STEPS, pct_start=0.16
    )
    path = folder(MODE)
    if not a.smoke:
        path.mkdir(exist_ok=True, parents=True)
    model = path / "names.safetensors"
    best, chosen = -1, None
    entries = []
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        net.train()
        peak = 0
        ls = []
        for j, b in enumerate(batches(root, by, rng, a.smoke), 1):
            args, y = camera(b, dev)
            opt.zero_grad(set_to_none=True)
            out = net(*args)
            loss = criterion(out, y, weight)
            # Per-frame term. A distant pool is not drowned out by a whole lake.
            log = out[0][:, 1:].log_softmax(1)
            truth = F.one_hot(y.long(), 4)[..., 1:].permute(0, 3, 1, 2).float()
            votes = truth.sum((1, 2, 3))
            chosen_views = (votes >= 5).float()
            conditional = -(truth * log).sum((1, 2, 3)) / votes.clamp_min(1)
            loss = loss + 0.32 * (conditional * chosen_views).sum() / chosen_views.sum().clamp_min(
                1
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            ls.append(loss.detach())
            if j % 16 == 0:
                peak = max(peak, used_mib(dev))
        stats = evaluate(net, root, dev, smoke=a.smoke)
        m = stats["mixed"]
        value = 0.70 * m["miou_types"] + 0.30 * m["water_iou"]
        avg = float(torch.stack(ls).mean())
        if not np.isfinite(avg + value):
            raise ValueError("instability")
        wall = round(perf_counter() - start, 2)
        peak = max(peak, used_mib(dev))
        print(
            "epoch",
            MODE,
            epoch,
            round(avg, 5),
            round(value, 5),
            np.round(m["iou"], 4),
            wall,
            peak,
            flush=True,
        )
        if a.smoke:
            return
        if j != STEPS:
            raise ValueError("wrong training exposure")
        entries.append(
            dict(epoch=epoch, loss=avg, score=value, seconds=wall, driver_mib=peak, stats=stats)
        )
        if value > best:
            best, chosen = value, epoch
            save(net, model)
    del net, opt, schedule, out, ls
    if dev == "mps":
        torch.mps.empty_cache()
    test = Expert().eval()
    test.load_state_dict(load_file(str(model)))
    note = dict(
        mode=MODE,
        source=sources(),
        initial=digest(SOURCE),
        seed=SEED,
        labels=["none", "river", "lake", "pool"],
        fit=list(FIT),
        validation=list(CALIBRATION),
        sampler="Two draws per class, uniform across eligible source shards, square root of clipped area for choosing a frame, then a crop containing the requested class, or a random crop for background.",
        chosen=chosen,
        selection="0.7 mean IoU for three water types + 0.3 water IoU on the same calibration images as the paired controls",
        epochs=EPOCHS,
        steps=STEPS,
        batch=BATCH,
        crop=CROP,
        device=dev,
        torch=str(torch.__version__),
        limit_gib=a.memory_gib,
        trainable_parameters=size,
        learned=digest(model),
        export=export(test, root, path / "names.onnx"),
    )
    write(path / "model.json", note)
    write(history(MODE), dict(model=note, corpus=counts, areas=bins, history=entries))
    check(MODE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--memory-gib", type=float, default=2.1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check(MODE)
        if read(history(MODE))["model"]["initial"] != digest(SOURCE):
            raise ValueError("initial weights changed")
    else:
        train(a)
