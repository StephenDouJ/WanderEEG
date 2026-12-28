"""Download the Groningen EEG recordings and verify their checksums."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import zipfile

import requests


ROOT = Path(__file__).resolve().parents[1] / "data" / "groningen"
SOURCE = "https://gin.g-node.org/cyj.sci/mind_wandering_EEG"
REVISION = "d4f49244e5e480442abc179260c5f320db926459"
CHUNK = 1024 * 1024


def metadata(destination, checkout):
    target = destination / "source_metadata.zip"
    if not target.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            if checkout is None:
                checkout = Path(tmp) / "index"
                subprocess.run(["git", "clone", "--no-checkout", SOURCE + ".git", str(checkout)], check=True)
            output = target.with_suffix(".zip.part")
            subprocess.run(
                [
                    "git",
                    "-c",
                    "core.autocrlf=false",
                    "-c",
                    "core.eol=lf",
                    "-C",
                    str(checkout),
                    "archive",
                    "--format=zip",
                    "-o",
                    str(output),
                    REVISION,
                ],
                check=True,
            )
            output.replace(target)
    files = []
    with zipfile.ZipFile(target) as package:
        if package.comment.decode("ascii") != REVISION:
            raise ValueError("The metadata archive is not from the requested GIN commit")
        for info in package.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Unexpected archive path {name}")
            blob = package.read(info)
            if name.endswith(".bdf"):
                pointer = re.fullmatch(rb"/annex/objects/MD5-s(\d+)--([\da-f]{32})\s*", blob)
                if not pointer:
                    raise ValueError(f"Unsupported annex pointer {name}")
                files.append((name, int(pointer[1]), pointer[2].decode()))
            else:
                path = destination / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists() or path.read_bytes() != blob:
                    temp = path.with_suffix(path.suffix + ".part")
                    temp.write_bytes(blob)
                    temp.replace(path)
    return files


def download_file(destination, item):
    name, size, md5 = item
    path = destination / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            if path.stat().st_size == size and hashlib.file_digest(stream, "md5").hexdigest() == md5:
                return name, size, md5
        raise ValueError(f"Pre-existing file failed GIN checksum: {name}")
    partial = path.with_suffix(".bdf.part")
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                raise ValueError(f"Oversize partial {name}")
            if offset < size:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with requests.get(
                    f"{SOURCE}/raw/master/{name}", stream=True, headers=headers, timeout=(20, 90)
                ) as response:
                    response.raise_for_status()
                    remaining_prefix = 0
                    if response.status_code == 206:
                        if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise IOError(f"Wrong resume offset {name}")
                    elif response.status_code == 200:
                        remaining_prefix = offset
                    else:
                        raise IOError(f"Unexpected HTTP status {response.status_code}")
                    # Some GIN servers return the whole object for a Range request.
                    with partial.open("ab") as output, partial.open("rb") as previous:
                        for chunk in response.iter_content(CHUNK):
                            if remaining_prefix:
                                take = min(len(chunk), remaining_prefix)
                                if previous.read(take) != chunk[:take]:
                                    raise ValueError(f"Saved prefix differs from GIN: {name}")
                                remaining_prefix -= take
                                chunk = chunk[take:]
                            if output.tell() + len(chunk) > size:
                                raise ValueError(f"Response exceeds published size: {name}")
                            output.write(chunk)
            if partial.stat().st_size != size:
                raise IOError(f"Incomplete response for {name}: {partial.stat().st_size}/{size}")
            with partial.open("rb") as stream:
                if stream.read(8) != b"\xffBIOSEMI":
                    raise ValueError(f"Expected BioSemi BDF: {name}")
                stream.seek(0)
                if hashlib.file_digest(stream, "md5").hexdigest() != md5:
                    raise ValueError(f"Published MD5 differs: {name}")
            partial.replace(path)
            print(f"verified {name} ({size:,} bytes)", flush=True)
            return name, size, md5
        except (requests.RequestException, IOError) as exc:
            if attempt == 4 or isinstance(exc, OSError) and exc.errno == 28:
                raise
            print(f"retry {name}: {exc}", flush=True)
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT)
    parser.add_argument("--metadata-checkout", type=Path)
    parser.add_argument("--cohort", choices=["2019", "2020"], required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--metadata-only", action="store_true", help="Fetch only public event and behavior files, skip EEG"
    )
    parser.add_argument(
        "--authors", action="store_true", help="Obtain the Study A event masks and channel definitions"
    )
    args = parser.parse_args()
    if args.authors:
        target = Path(__file__).resolve().parents[1] / "upstream/MW_EEG_CNN"
        rev = "c18d6233f989ef800efede24239b810f1cab0c69"
        if not target.exists():
            target.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                source = Path(folder) / "authors"
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--no-checkout",
                        "https://github.com/christina109/MW_EEG_CNN.git",
                        str(source),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "git",
                        "-c",
                        "core.autocrlf=false",
                        "-C",
                        str(source),
                        "checkout",
                        rev,
                        "--",
                        "3data/urevent_matfile",
                        "code_matlab",
                    ],
                    check=True,
                )
                target.mkdir()
                for name in ("3data", "code_matlab"):
                    shutil.copytree(source / name, target / name)
        if (
            len(list((target / "3data/urevent_matfile").glob("*.mat"))) < 60
            or not (target / "code_matlab/bs2is.mat").exists()
        ):
            raise ValueError("Incomplete Study A event files. Check upstream/MW_EEG_CNN.")
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    all_files = metadata(destination, args.metadata_checkout)
    if args.metadata_only:
        print("Public metadata ready.")
        return
    files = [item for item in all_files if item[0].startswith(f"dataset_{args.cohort}/")]
    expected = 60 if args.cohort == "2019" else 30
    if len(files) != expected:
        raise ValueError(f"Unexpected number of recordings {len(files)}")
    existing_bytes = sum(
        (
            (destination / name).stat().st_size
            if (destination / name).is_file()
            else (
                (destination / name).with_suffix(".bdf.part").stat().st_size
                if (destination / name).with_suffix(".bdf.part").is_file()
                else 0
            )
        )
        for name, _, _ in files
    )
    required = sum(size for _, size, _ in files) - existing_bytes
    print(f"{args.cohort}: {len(files)} recordings, {required:,} bytes remaining", flush=True)
    if shutil.disk_usage(destination).free < required:
        raise OSError("Insufficient free space for the complete requested cohort")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = list(pool.map(lambda item: download_file(destination, item), files))
    out = destination / f"dataset_{args.cohort}" / "verified_recordings.json"
    tmp = out.with_suffix(".json.part")
    tmp.write_text(
        json.dumps(
            dict(
                source=SOURCE,
                revision=REVISION,
                md5_source="GIN annex keys",
                recordings=completed,
                bytes=sum(s for _, s, _ in completed),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
