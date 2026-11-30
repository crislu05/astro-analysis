"""Metcalfe Stage 3, test 3.5: sensitivity of the model counts to t_gal, z_f, IMF and dust.

Run from the repository root (after metcalfe_compare.py, for the data/model row):
    python run_metcalfe/metcalfe_sensitivity.py
Outputs: result/metcalfe/sensitivity.json, sensitivity.md and sensitivity.png.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from metcalfe.sensitivity.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
