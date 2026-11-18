from pathlib import Path
from rosbags.rosbag1 import Reader

DEFAULT_ROOT = Path(__file__).resolve().parent / "forzaeth-sysid-benchmark"

def load_forzaeth_prepared(root: str | Path | None = None):
    root = DEFAULT_ROOT if root is None else Path(root)
    bag_path = root / "data" / "train" / "ex-easy-r1_2023-06-12-20-54-23.bag"
    
    if not bag_path.is_file():
        raise FileNotFoundError(f"Dataset bag not found at {bag_path}. Run fetch.py first.")
        
    topics_found = {}
    with Reader(bag_path) as reader:
        for connection in reader.connections:
            topics_found[connection.topic] = connection.msgtype
            
    return topics_found