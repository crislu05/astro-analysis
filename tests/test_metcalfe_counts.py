"""Metcalfe Stage 2: passbands, colours, [K+E] in every band, count integral."""

import pytest

from metcalfe.passbands.response import missing_files
from metcalfe.stella_population.data_paths import default_bc95_paths


@pytest.mark.skipif(bool(missing_files()) or bool(default_bc95_paths().missing()), reason="BC95 or filter files missing")
def test_metcalfe_counts_validation():
    from metcalfe.counts.validate import run_validation

    assert run_validation(("legacy", "updated", "updated_tgal_12p5"))
