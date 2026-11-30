"""Metcalfe Component C §C2–C6: tau fits, legacy regression, [K+E] grids.

Run:
    python run_metcalfe/metcalfe_component_c_fit.py --selftest
    python run_metcalfe/metcalfe_component_c_fit.py

Outputs: result/metcalfe/component_c_tau.json, component_c_kegrid.npz, component_c_evolution.png.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from metcalfe.stella_population.component_c.cli import main

if __name__ == "__main__":
    main()