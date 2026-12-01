"""Fetch the Stanford DDL Vehicle Dynamics Dataset (purl.stanford.edu/hh613qz0317).

    python -m ackermann.data.fetch

Downloads every CSV listed in the deposit's metadata into ``DEFAULT_ROOT``.
Files already present at the expected size are skipped.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import requests

DRUID = "hh613qz0317"
META_URL = f"https://purl.stanford.edu/{DRUID}.json"
STACKS_BASE = f"https://stacks.stanford.edu/file/druid:{DRUID}"
DEFAULT_ROOT = Path(__file__).resolve().parent / "stanford-ddl-benchmark"
HEADERS = {"User-Agent": "learned-dynamics-and-symmetry-fetch"}


def _get(url: str, timeout: float, stream: bool = False) -> requests.Response:
    response = requests.get(url, headers=HEADERS, timeout=timeout, stream=stream)
    response.raise_for_status()
    return response


def _iter_files(node: object):
    """Recursively extract ``(filename, size)`` pairs from Stanford Cocina JSON."""
    if isinstance(node, dict):
        if "filename" in node:
            yield node["filename"], int(node.get("size", 0))
        for value in node.values():
            yield from _iter_files(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_files(item)


def fetch(root: Path = DEFAULT_ROOT) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    print(f"metadata {META_URL}", flush=True)
    files = list(dict.fromkeys(_iter_files(_get(META_URL, timeout=30).json())))
    if not files:
        raise RuntimeError(f"no files listed in {META_URL}; download manually from https://purl.stanford.edu/{DRUID}")

    for k, (filename, size) in enumerate(files, start=1):
        dest = root / filename
        if dest.is_file() and (size == 0 or dest.stat().st_size == size):
            print(f"[{k}/{len(files)}] skip {filename}", flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{k}/{len(files)}] {filename} ({size / 1e6:.1f} MB)", flush=True)
        partial = dest.with_suffix(dest.suffix + ".part")
        with _get(f"{STACKS_BASE}/{quote(filename)}", timeout=60, stream=True) as response, open(partial, "wb") as out:
            for chunk in response.iter_content(chunk_size=1 << 20):
                out.write(chunk)
        partial.replace(dest)

    print(f"done: {root}", flush=True)
    return root


if __name__ == "__main__":
    fetch()
