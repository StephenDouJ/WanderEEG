"""Fetch only the pinned upstream files selected for the five comparators."""

import csv, hashlib, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from protocol import CACHE


def ensure():
    with (HERE / "upstream.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            dest = CACHE / row["path"]
            if not dest.resolve().is_relative_to((CACHE / "src").resolve()):
                raise ValueError(dest)
            if dest.exists():
                data = dest.read_bytes()
            else:
                with urllib.request.urlopen(row["original_url"], timeout=60) as src:
                    data = src.read()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Wrong checksum for {dest}")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)


if __name__ == "__main__":
    ensure()
