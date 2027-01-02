"""Create six-byte corridor priors solely from an earlier patrol's recordings.

The predictor has no simulator path, route, endpoint, reference classes or
reference elevation input. The transfer arm reuses the published RGB model
without fitting on any new image. The other two use a small ONNX graph.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from guard_study import SPEEDS, Guard
from sweep_flights import BASE, ROOT, TILES, digest, read, tiles, verify
from sweep_inputs import CHANNELS, RGB_CHANNELS, describe, load_capture

from bevflight.report import dumps
from bevflight.vision.swath_map import MODES, SOURCE, SurveyMap, pack
from bevflight.zurich import IDS

DEFAULT = ROOT / "examples/zurich/sweeps"
AERIAL = ROOT / "examples/zurich/charts"
AREAS = ("district", "expansion")


def variant(p):
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--rolling", action="store_true", help="moving-aim patrol")
    opt.add_argument("--guard", type=int, choices=SPEEDS, help="speed of a guarded patrol in m/s")


def choose(a):
    """One name both for the raw recorder and the derived forecasts."""
    if a.guard is not None:
        return Path("guarded") / str(a.guard)
    return Path("rolling") if a.rolling else Path()


def acquisition(a):
    name = choose(a)
    return "corners" if name == Path() else name.as_posix()


def verify_capture(a, key):
    guard = None if a.guard is None else Guard(a.guard)
    return verify(a.storage, key, rolling=a.rolling, guard=guard)


def checkpoint(folder, mode):
    if mode == "transfer":
        source = AERIAL / "decoder.safetensors"
        config = read(AERIAL / "model.json")
        model_sha = config["sha256"]
        if config["model"] != "joint":
            raise ValueError("expected the existing RGB chart decoder")
    else:
        source = folder / mode / "prob.onnx"
        config = read(folder / mode / "model.json")
        model_sha = config["onnx_sha256"]
        if config["mode"] != mode or config["channels"] != (
            RGB_CHANNELS if mode == "rgb" else CHANNELS
        ):
            raise ValueError("wrong survey checkpoint")
    if (
        digest(source) != model_sha
        or config["class_ids"] != IDS.tolist()
        or set(config["train"] + config["dev"]) != set(TILES)
    ):
        raise ValueError("unexpected model, classes or fitting tiles")
    return config, source, model_sha


def predictor(a, mode):
    config, source, _ = checkpoint(a.models, mode)
    if mode == "transfer":
        import torch
        from chart_features import descriptors
        from chart_texture import texture
        from safetensors.torch import load_file
        from train_chart import Pair, logits, network

        from bevflight.vision.runtime import setup, used_mib
        from bevflight.vision.transfer import DepthEncoder

        if a.encoder is None or digest(a.encoder) != config["encoder_sha256"]:
            raise ValueError("supply the matching local frozen Small encoder")
        device = setup(a.device, memory_gib=a.memory_gib)
        encoder = DepthEncoder(a.encoder, 14).eval()
        if device != "cpu":
            encoder.half()
        encoder.to(device)
        net = network(config["model"], config["dims"])
        net.load_state_dict(load_file(str(source)))
        net.eval().to(device)

        @torch.inference_mode()
        def predict(rgb, _top, _seen):
            x = Pair(descriptors(encoder, rgb, batch=1), texture(rgb))
            z = logits(net, x, device) / config["calibration"]["temperature"]
            p = torch.from_numpy(z).softmax(-1).numpy()
            return p, used_mib(device)

        return predict, dict(
            device=device, encoder_fp16=device != "cpu", encoder=config["encoder_sha256"]
        )

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    ort_net = ort.InferenceSession(str(source), opts, providers=["CPUExecutionProvider"])

    def predict(rgb, top, seen):
        # Georectification and mask are the same for both models. RGB only
        # gets the first 28 appearance channels, regardless of the top array.
        x = describe(rgb, top if mode == "relief" else np.zeros_like(top), seen)
        pred = ort_net.run(["prob"], {"features": x[None, : config["channels"]]})[0]
        return pred[0].transpose(1, 2, 0), 0

    return predict, dict(device="ONNX CPU", channels=config["channels"])


def forecast(a, panel, mode, keys, records):
    folder = a.out / panel / mode
    folder.mkdir(exist_ok=True, parents=True)
    _, _, model_sha = checkpoint(a.models, mode)
    infer, setting = predictor(a, mode)
    meta = dict(
        source=SOURCE,
        mode=mode,
        panel=panel,
        model_sha256=model_sha,
        class_ids=IDS.tolist(),
        settings=setting,
        acquisition=acquisition(a),
        tiles={},
    )
    for key in keys:
        row = verify_capture(a, key)
        if row != records[key]:
            raise ValueError("mismatched capture")
        t = perf_counter()
        rgb, hits, z = load_capture(a.storage, key)
        seen = hits > 0
        p, used = infer(rgb, z, seen)
        prob = pack(p, seen)
        target = folder / (key + ".npz")
        np.savez_compressed(target, prob=prob)
        meta["tiles"][key] = dict(
            sha256=digest(target),
            bytes=target.stat().st_size,
            observed=row["observed"],
            rgb_sha256=row["rgb_sha256"],
            range_sha256=row["range_sha256"],
            elapsed_s=round(perf_counter() - t, 4),
            driver_mib=used,
        )
        print(panel, mode, key, row["observed"], used, meta["tiles"][key]["elapsed_s"], flush=True)
    (folder / "tiles.json").write_text(dumps(meta) + "\n")


def check(a, panel, mode, keys, records):
    folder = a.out / panel / mode
    prior = SurveyMap(folder)
    info = prior.meta
    config, _, model_sha = checkpoint(a.models, mode)
    if (
        list(info["tiles"]) != list(keys)
        or info["panel"] != panel
        or info.get("acquisition") != acquisition(a)
        or info["mode"] != mode
        or info["model_sha256"] != model_sha
        or mode == "transfer"
        and config["encoder_sha256"] != info["settings"]["encoder"]
    ):
        raise ValueError("wrong pilot predictions or model")
    for key in keys:
        record = records[key]
        row = info["tiles"][key]
        if any(row[k] != record[k] for k in ("rgb_sha256", "range_sha256", "observed")):
            raise ValueError("wrong source")
        # Reads and validates its SHA, type, total mass and spatial layout.
        prior.probability(key, (0, 0, 1000, 1000), IDS[0])
        path = folder / (key + ".npz")
        with np.load(path, allow_pickle=False) as d:
            if d.files != ["prob"] or path.stat().st_size != row["bytes"]:
                raise ValueError("a forecast may contain only six posterior bytes per cell")
            unknown = np.all(d["prob"] == 42, axis=-1)
        if unknown.sum() < 40000 - row["observed"]:
            raise ValueError("unknown cell count mismatch")
        if a.verify:
            _, hits, _ = load_capture(a.storage, key)
            if (not np.all(unknown[hits == 0])) or record != verify_capture(a, key):
                raise ValueError("unseen regions must remain unknown")
    print(panel, mode, len(keys), prior.digest[:12], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", nargs="+", choices=AREAS, default=list(AREAS))
    p.add_argument("--mode", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--storage", type=Path, default=ROOT / "runs/sweeps")
    p.add_argument("--models", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--memory-gib", type=float, default=3.0)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--verify", action="store_true", help="verify posterior holes against original returns"
    )
    variant(p)
    a = p.parse_args()
    repo = BASE / choose(a)
    a.storage = a.storage / choose(a)
    a.out = a.out / choose(a)
    for panel in a.panel:
        records = read(repo / (panel + ".json"))
        keys = tiles(panel)
        for mode in a.mode:
            if not a.check:
                forecast(a, panel, mode, keys, records)
            check(a, panel, mode, keys, records)


if __name__ == "__main__":
    main()
