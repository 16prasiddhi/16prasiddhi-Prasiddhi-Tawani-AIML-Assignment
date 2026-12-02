from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = ROOT / "outputs"

for directory in (RAW_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

SYMBOL = "DEMO"
