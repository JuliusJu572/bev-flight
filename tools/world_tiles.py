"""Separate multiscale RGB-only box provider, using local user weights."""

from world_boxes import serve

if __name__ == "__main__":
    serve(tiles=True)
