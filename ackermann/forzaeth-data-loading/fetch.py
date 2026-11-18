import requests
from pathlib import Path
from tqdm import tqdm

API_URL = "https://zenodo.org/api/records/12536536"
DATA_DIR = Path("forzaeth-sysid-benchmark") / "data"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def fetch_all() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    record = requests.get(API_URL, headers=HEADERS).json()

    for f in record["files"]:
        name = f["key"]
        if not name.endswith(".bag"):
            continue

        dest = DATA_DIR / name
        expected_size = f["size"]
        if dest.is_file() and dest.stat().st_size == expected_size:
            print(f"Skipping {name} (already downloaded)")
            continue

        url = f["links"]["self"]
        resp = requests.get(url, headers=HEADERS, stream=True)
        resp.raise_for_status()

        with open(dest, "wb") as out, tqdm(
            desc=name, total=expected_size, unit="B", unit_scale=True, unit_divisor=1024
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                out.write(chunk)
                bar.update(len(chunk))

    return DATA_DIR


if __name__ == "__main__":
    fetch_all()