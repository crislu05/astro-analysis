"""Metcalfe Stage 2: evolving counts in b_J, r_F and the SWIRE bands U, g', r', i'.

Run from the repository root:
    python run_metcalfe/metcalfe_counts.py                  # checks, tables, outputs, figures
    python run_metcalfe/metcalfe_counts.py --validate-only
    python run_metcalfe/metcalfe_counts.py --configs updated

Needs data/bc95/ (Component C) and data/filters/ (four SVO KPNO Mosaic curves).
Outputs: result/metcalfe/counts_model_<config>.json, counts_kegrid_<config>.npz, figures.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from metcalfe.counts.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
