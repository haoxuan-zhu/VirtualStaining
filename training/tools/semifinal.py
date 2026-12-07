"""Works from any working directory; no installation or runtime download needed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aic_staining.semifinal.cli import main

if __name__ == "__main__":
    main()
