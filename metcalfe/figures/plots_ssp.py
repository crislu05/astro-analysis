"""Figures F1–F5: SSP data and convolution context."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metcalfe.figures.config import SHOW_AGES_YR, STYLES
from metcalfe.figures.data import Bc95FigureData, band_flux_value, uv_band, vega_colour_value
from metcalfe.figures.style import age_label, save_figure
from metcalfe.stella_population.component_c.config import (
    B_PHOTOGRAPHIC_ID,
    JOHNSON_B_ID,
    JOHNSON_K_ID,
    JOHNSON_V_ID,
    R_PHOTOGRAPHIC_ID,
)


def figure_ssp_spectra(data: Bc95FigureData, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    peak = 0.0
    for age, style in zip(SHOW_AGES_YR, STYLES):
        index = data.nearest_age_index(age)
        spectrum = data.ssp.spectra[index]
        positive = spectrum > 0
        axis.loglog(
            data.wavelengths[positive],
            (data.wavelengths * spectrum)[positive],
            ls=style,
            color="k",
            lw=0.9,
            label=age_label(data.ages_yr[index]),
        )
        peak = max(peak, float(np.max((data.wavelengths * spectrum)[positive])))
    axis.set_ylim(peak * 1e-7, peak * 3)
    axis.axvline(912.0, color="0.6", lw=0.7)
    axis.axvline(4000.0, color="0.6", lw=0.7)
    axis.text(930, peak * 3e-7, "912 Å", fontsize=7, color="0.4")
    axis.text(4100, peak * 3e-7, "4000 Å", fontsize=7, color="0.4")
    axis.set_xlim(500, 5e4)
    axis.set_xlabel(r"rest wavelength $\lambda$ [Å]")
    axis.set_ylabel(r"$\lambda L_\lambda$ [$L_\odot$ per $M_\odot$ formed]")
    axis.legend(frameon=False, fontsize=8, title="SSP age", title_fontsize=8, ncol=2)
    save_figure(figure, output_dir, "f1_ssp_spectra")


def figure_ssp_map(data: Bc95FigureData, output_dir: Path) -> None:
    keep = data.ages_yr > 0
    ages = data.ages_yr[keep]
    window = (data.wavelengths >= 500) & (data.wavelengths <= 5e4)
    image = np.log10(np.clip(data.ssp.spectra[keep][:, window] * data.wavelengths[window], 1e-12, None))
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    mesh = axis.pcolormesh(
        data.wavelengths[window],
        ages / 1e9,
        image,
        shading="auto",
        cmap="magma",
        vmin=np.percentile(image, 5),
        vmax=image.max(),
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"rest wavelength $\lambda$ [Å]")
    axis.set_ylabel("SSP age [Gyr]")
    colourbar = figure.colorbar(mesh, ax=axis)
    colourbar.set_label(r"$\log_{10}\lambda L_\lambda$")
    save_figure(figure, output_dir, "f2_ssp_map")


def figure_age_grid(data: Bc95FigureData, output_dir: Path) -> None:
    ages = data.ages_yr[data.ages_yr > 0]
    steps = np.diff(data.ages_yr)[1:]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    axes[0].semilogx(ages / 1e9, np.arange(1, len(ages) + 1), "k.", ms=2)
    axes[0].set_xlabel("SSP age [Gyr]")
    axes[0].set_ylabel("grid index")
    axes[1].loglog(data.ages_yr[2:] / 1e9, steps / 1e9, "k.", ms=2)
    for tau, style in zip((0.5, 2.5, 9.0), STYLES[1:]):
        axes[1].axhline(tau, color="0.55", lw=0.8, ls=style, label=rf"$\tau={tau}$ Gyr")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].set_xlabel("SSP age [Gyr]")
    axes[1].set_ylabel(r"step $\Delta t$ to the previous age [Gyr]")
    for axis, tag in zip(axes, "ab"):
        axis.text(0.05, 0.9, f"({tag})", transform=axis.transAxes)
    save_figure(figure, output_dir, "f3_age_grid")


def figure_fading_and_mass(data: Bc95FigureData, output_dir: Path) -> None:
    ages = data.ages_yr[data.ages_yr > 0]
    indices = np.where(data.ages_yr > 0)[0]
    reference = data.nearest_age_index(1e9)
    bands = [
        ("1500 Å", uv_band()),
        ("B", data.band(JOHNSON_B_ID)),
        ("V", data.band(JOHNSON_V_ID)),
        ("K", data.band(JOHNSON_K_ID)),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for (name, band), style in zip(bands, STYLES):
        values = np.array([band_flux_value(data.wavelengths, data.ssp.spectra[i], band) for i in indices])
        normalised = values / band_flux_value(data.wavelengths, data.ssp.spectra[reference], band)
        axes[0].loglog(ages / 1e9, normalised, ls=style, color="k", label=name)
    axes[0].set_xlabel("SSP age [Gyr]")
    axes[0].set_ylabel(r"$L_X(t)/L_X(1\,{\rm Gyr})$")
    axes[0].legend(frameon=False, fontsize=8)
    extras = data.ssp.extras
    if "stellar_mass" in extras:
        axes[1].semilogx(ages / 1e9, extras["stellar_mass"][indices], "k-", label="stars + remnants")
    if "remnant_mass" in extras:
        axes[1].semilogx(ages / 1e9, extras["remnant_mass"][indices], "k--", label="remnants")
    axes[1].set_xlabel("SSP age [Gyr]")
    axes[1].set_ylabel(r"mass per $M_\odot$ formed")
    axes[1].legend(frameon=False, fontsize=8)
    for axis, tag in zip(axes, "ab"):
        axis.text(0.05, 0.08, f"({tag})", transform=axis.transAxes)
    save_figure(figure, output_dir, "f4_fading_and_mass")


def figure_ssp_colours(data: Bc95FigureData, output_dir: Path) -> None:
    indices = np.where(data.ages_yr > 0)[0]
    ages = data.ages_yr[indices]
    pairs = [
        ("B - V", JOHNSON_B_ID, JOHNSON_V_ID),
        ("V - K", JOHNSON_V_ID, JOHNSON_K_ID),
        ("b - r", B_PHOTOGRAPHIC_ID, R_PHOTOGRAPHIC_ID),
    ]
    figure, axis = plt.subplots(figsize=(6.0, 3.3))
    for (name, one, two), style in zip(pairs, STYLES):
        values = []
        for i in indices:
            spectrum = data.ssp.spectra[i]
            ok = band_flux_value(data.wavelengths, spectrum, data.band(one)) > 0 and band_flux_value(
                data.wavelengths, spectrum, data.band(two)
            ) > 0
            values.append(
                vega_colour_value(data, spectrum, data.band(one), data.band(two)) if ok else np.nan
            )
        values = np.array(values)
        axis.semilogx(ages / 1e9, values, ls=style, color="k", label=name)
    axis.set_xlabel("SSP age [Gyr]")
    axis.set_ylabel("colour [Vega mag]")
    axis.legend(frameon=False, fontsize=8)
    save_figure(figure, output_dir, "f5_ssp_colours")