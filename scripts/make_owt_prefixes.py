"""Write prefixes of a corpus at several sizes, each cut at a document boundary.

Each prefix holds the first N bytes of the source, extended to the end of the
next special token, so no document is split. Existing prefixes are kept.

    .venv/bin/python scripts/make_owt_prefixes.py data/owt-train.txt data/owt_prefix 2M 8M 32M 128M 512M 2G 8G

Output files are named <out_dir>/owt_<size>.txt, e.g. data/owt_prefix/owt_2M.txt.
"""
import argparse
import shutil
from pathlib import Path

UNITS = {"K": 1024, "M": 1024**2, "G": 1024**3}
COPY_BLOCK = 64 * 1024**2


def parse_size(label: str) -> int:
    return int(label[:-1]) * UNITS[label[-1].upper()]


def boundary_after(f, offset: int, token: bytes) -> int:
    """Return the offset just past the first `token` that ends at or after `offset`."""
    start = max(0, offset - len(token))
    f.seek(start)
    pos = start
    tail = b""
    while True:
        block = f.read(1024**2)
        if not block:
            return pos  # no further token: use the end of the file
        buf = tail + block
        idx = buf.find(token)
        if idx != -1:
            return pos - len(tail) + idx + len(token)
        tail = buf[-(len(token) - 1):]
        pos += len(block)


def write_prefix(src: Path, dst: Path, size: int, token: bytes) -> None:
    with open(src, "rb") as f:
        end = boundary_after(f, size, token)
        f.seek(0)
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "wb") as out:
            remaining = end
            while remaining:
                block = f.read(min(COPY_BLOCK, remaining))
                out.write(block)
                remaining -= len(block)
    tmp.rename(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("sizes", nargs="+", help="e.g. 2M 8M 2G")
    parser.add_argument("--token", default="<|endoftext|>")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_size = args.source.stat().st_size
    needed = sum(parse_size(s) for s in args.sizes
                 if not (args.out_dir / f"owt_{s}.txt").exists())
    free = shutil.disk_usage(args.out_dir).free
    if needed > free:
        raise SystemExit(f"Need ~{needed / 1024**3:.1f} GiB, only {free / 1024**3:.1f} GiB free")

    for label in args.sizes:
        dst = args.out_dir / f"owt_{label}.txt"
        size = parse_size(label)
        if dst.exists():
            print(f"exists : {dst} ({dst.stat().st_size} bytes)")
            continue
        if size >= src_size:
            print(f"skip   : {label} is not smaller than the source ({src_size} bytes)")
            continue
        write_prefix(args.source, dst, size, args.token.encode("utf-8"))
        print(f"wrote  : {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
