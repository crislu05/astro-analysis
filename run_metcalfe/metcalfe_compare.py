"""Metcalfe Stage 5: model against the SWIRE number counts in U, g', r', i'.

Run from the repository root after the pipeline counts stage for each band:
    python run_metcalfe/metcalfe_compare.py
Outputs: result/metcalfe/comparison.json and comparison.png.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from metcalfe.comparison.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
