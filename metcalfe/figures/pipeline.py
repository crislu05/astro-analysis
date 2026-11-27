"""Generate all BC95 illustrative figures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from metcalfe.figures.data import Bc95FigureData, find_paths
from metcalfe.figures.plots_component_c import (
    figure_convolution,
    figure_filters_vega,
    figure_k_and_e,
    figure_redshifted,
    figure_tau_fit,
)
from metcalfe.figures.plots_ssp import (
    figure_age_grid,
    figure_fading_and_mass,
    figure_ssp_colours,
    figure_ssp_map,
    figure_ssp_spectra,
)
from metcalfe.figures.style import use_publication_style

PlotFn = Callable[[Bc95FigureData, Path], None]

PLOT_FUNCTIONS: tuple[tuple[str, PlotFn], ...] = (
    ("f1_ssp_spectra", figure_ssp_spectra),
    ("f2_ssp_map", figure_ssp_map),
    ("f3_age_grid", figure_age_grid),
    ("f4_fading_and_mass", figure_fading_and_mass),
    ("f5_ssp_colours", figure_ssp_colours),
    ("f6_filters_vega", figure_filters_vega),
    ("f7_convolution", figure_convolution),
    ("f8_tau_fit", figure_tau_fit),
    ("f9_redshifted", figure_redshifted),
    ("f10_k_and_e", figure_k_and_e),
)


def generate_all_figures(output_dir: Path, bc95_dir: Path | str | None = None) -> Bc95FigureData:
    use_publication_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = Bc95FigureData(find_paths(bc95_dir))
    print(
        f"SSP: {len(data.ages_yr)} ages, {len(data.wavelengths)} wavelengths; "
        f"tau=1 file {'found' if data.tau1 is not None else 'not found'}"
    )
    for stem, plot_fn in PLOT_FUNCTIONS:
        plot_fn(data, output_dir)
        print(f"  wrote {stem}")
    return data