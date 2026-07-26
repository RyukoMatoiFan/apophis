"""Source-checkout wrapper for ``apophis-merge``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from apophis.merge_lora import main


if __name__ == "__main__":
    main()
