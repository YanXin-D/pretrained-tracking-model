"""Internal entrypoint, invoked with the model's isolated Python interpreter."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference.worker import main

if __name__ == "__main__":
    raise SystemExit(main(ROOT))
