"""Fetch and check a pinned upstream checkpoint. Base and Large are CC BY-NC 4.0."""

import argparse
from pathlib import Path
from urllib.request import Request, urlopen

from bevflight.vision.transfer import SOURCES, verify


def fetch(path, size="small"):
    source, revision, digest = SOURCES[size]
    if path.exists():
        verify(path, digest)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    url = f"https://huggingface.co/{source}/resolve/{revision}/model.safetensors"
    # Keep incomplete downloads for resuming. Only a verified digest is promoted.
    offset = temp.stat().st_size if temp.exists() else 0
    request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urlopen(request, timeout=180) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("Unexpected partial response")
        elif response.status == 200:
            offset = 0
        else:
            raise ValueError("Unexpected HTTP status")
        with temp.open("ab" if offset else "wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
    try:
        verify(temp, digest)
    except ValueError:
        temp.unlink(missing_ok=True)
        raise
    temp.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--size",
        choices=tuple(SOURCES),
        default="small",
        help="Base and Large require noncommercial use",
    )
    args = cli.parse_args()
    dest = args.out or Path("runs/base") / f"{args.size}.safetensors"
    fetch(dest, args.size)
    print("Verified", dest)
