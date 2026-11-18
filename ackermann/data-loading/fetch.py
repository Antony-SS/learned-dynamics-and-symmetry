import requests
from pathlib import Path
from tqdm import tqdm

ZENODO_URL = "https://zenodo.org/records/12536536/files/ex-easy-r1_2023-06-12-20-54-23.bag?download=1"
DEFAULT_ROOT = Path("forzaeth-sysid-benchmark")

def fetch() -> Path:
    expected = DEFAULT_ROOT / "data" / "train" / "ex-easy-r1_2023-06-12-20-54-23.bag"
    if expected.is_file() and expected.stat().st_size > 100_000:
        print(f"ForzaETH benchmark already present under {DEFAULT_ROOT}")
        return DEFAULT_ROOT

    expected.parent.mkdir(parents=True, exist_ok=True)
    
    print("Connecting to Zenodo...")
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    }
    
    response = requests.get(ZENODO_URL, headers=headers, stream=True)
    
    if response.status_code != 200:
        raise ConnectionError(f"Failed to download. HTTP Status: {response.status_code}")

    # Get total file size from headers for the progress bar
    total_size = int(response.headers.get('content-length', 0))

    # Download with tqdm progress bar
    with open(expected, 'wb') as out_file, tqdm(
        desc="Downloading bag",
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            out_file.write(chunk)
            bar.update(len(chunk))

    print(f"\nFetched ForzaETH benchmark under {DEFAULT_ROOT}")
    return DEFAULT_ROOT

if __name__ == "__main__":
    fetch()