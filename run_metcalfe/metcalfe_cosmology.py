"""Metcalfe Component A: cosmology vs modern parameters."""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from metcalfe.cosmology.cli import main

if __name__ == "__main__":
    main()