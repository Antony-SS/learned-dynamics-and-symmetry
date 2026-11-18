"""Fetch the Stanford DDL Vehicle Dynamics Dataset (purl.stanford.edu/hh613qz0317)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.parse import quote

import requests
from tqdm import tqdm

DRUID = "hh613qz0317"
META_URL = f"https://purl.stanford.edu/{DRUID}.json"
STACKS_BASE = f"https://stacks.stanford.edu/file/druid:{DRUID}"
DEFAULT_ROOT = Path(__file__).resolve().parent / "stanford-ddl-benchmark"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def _iter_files(node: object):
    """Recursively extract (filename, size) pairs from Stanford Cocina JSON."""
    if isinstance(node, dict):
        if "filename" in node:
            yield node["filename"], node.get("size", 0)
        for v in node.values():
            yield from _iter_files(v)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_files(item)


def fetch() -> Path:
    data_dir = DEFAULT_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching metadata from {META_URL}...")
    meta = requests.get(META_URL, headers=HEADERS, timeout=30)
    meta.raise_for_status()
    files = list(dict.fromkeys(_iter_files(meta.json())))

    if not files:
        raise RuntimeError(
            f"No files found in {META_URL}. You may need to download manually from "
            f"https://purl.stanford.edu/{DRUID}"
        )

    for filename, expected_size in files:
        dest = data_dir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and (expected_size == 0 or dest.stat().st_size == expected_size):
            print(f"Skipping {filename} (already downloaded)")
            continue

        url = f"{STACKS_BASE}/{quote(filename)}"
        resp = requests.get(url, headers=HEADERS, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", expected_size or 0))

        with open(dest, "wb") as out, tqdm(
            desc=filename, total=total, unit="B", unit_scale=True, unit_divisor=1024
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                out.write(chunk)
                bar.update(len(chunk))

        if dest.suffix.lower() == ".zip":
            print(f"Extracting {filename}...")
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(data_dir)

    print(f"Done. Files saved under {data_dir}")
    return DEFAULT_ROOT


if __name__ == "__main__":
    fetch()