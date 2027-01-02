"""Record development-only model selection in a portable two-head manifest."""

import argparse

from air_pairs import KIT, digest
from transfer_paired import write
from transfer_water import selection


def select():
    chosen = selection()
    base = KIT / "paired"
    info = {
        "depth": chosen["depth"],
        "names": chosen["names"],
        "selection": "Three development tiles, separately for depth and type. No flight verdicts.",
        "sha256": {
            "depth": digest(base / chosen["depth"] / "head.onnx"),
            "names": digest(base / chosen["names"] / "names.onnx"),
        },
    }
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    info = select()
    write(KIT / "paired/surface.json", info, args.check)
    print(info)
