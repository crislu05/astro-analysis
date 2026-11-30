"""Backward-compatible entry; prefer ``run_metcalfe/metcalfe_cosmology.py`` or ``python -m metcalfe.cosmology``."""

from metcalfe.cosmology.cli import main

if __name__ == "__main__":
    main()