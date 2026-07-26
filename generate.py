"""Source-checkout wrapper for ``apophis-generate``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from apophis.generate import main


if __name__ == "__main__":
    main()
