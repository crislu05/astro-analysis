"""Figures F6–F10: photometry, convolution, tau fit, K+E."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metcalfe.cosmology.config import UPDATED
from metcalfe.cosmology.core import Cosmology
from metcalfe.figures.config import (
    K_E_TAUS_GYR,
    K_E_TGAL_GYR,
    K_E_TYPES,
    REDSHIFTS_SHOWN,
    SHOW_TAUS_GYR,
    STYLES,
    TAU1_CHECK_AGES_GYR,
    TAU_FIT_GALAXY_AGES_GYR,
)
from metcalfe.figures.data import (
    Bc95FigureData,
    band_flux_value,
    galaxy_type_by_name,
    vega_colour_value,
)
from metcalfe.figures.style import save_figure
from metcalfe.stella_population.component_c.config import (
    B_PHOTOGRAPHIC_ID,
    GALAXY_TYPES,
    JOHNSON_B_ID,
    JOHNSON_K_ID,
    JOHNSON_V_ID,
    R_PHOTOGRAPHIC_ID,
)
from metcalfe.stella_population.component_c.spectrum import galaxy_spectrum
from metcalfe.stella_population.sfr import exponential_sfr_spectrum


def figure_filters_vega(data: Bc95FigureData, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.0, 3.2))
    for filter_id, style in zip(
        (B_PHOTOGRAPHIC_ID, R_PHOTOGRAPHIC_ID, JOHNSON_B_ID, JOHNSON_V_ID, JOHNSON_K_ID), STYLES
    ):
        band = data.band(filter_id)
        axis.plot(
            band.wavelengths_aa,
            band.transmission / band.transmission.max(),
            ls=style,
            color="k",
            label=f"filter {filter_id}",
        )
    vega_wavelengths, vega_flux = data.vega
    window = (vega_wavelengths > 2500) & (vega_wavelengths < 26000)
    axis.plot(
        vega_wavelengths[window],
        vega_flux[window] / vega_flux[window].max(),
        color="0.6",
        lw=0.8,
        label="Vega (scaled)",
    )
    axis.set_xscale("log")
    axis.set_xlim(2500, 26000)
    axis.set_xlabel(r"wavelength [Å]")
    axis.set_ylabel("normalised transmission")
    axis.legend(frameon=False, fontsize=7, ncol=2)
    save_figure(figure, output_dir, "f6_filters_vega")


def figure_convolution(data: Bc95FigureData, output_dir: Path) -> None:
    n_panels = 3 if data.tau1 is not None else 2
    figure, axes = plt.subplots(1, n_panels, figsize=(3.6 * n_panels, 3.1))
    t_gal = 13.0
    population_age = np.linspace(0, t_gal, 400)
    for tau, style in zip(SHOW_TAUS_GYR, STYLES):
        weight = np.exp(-(t_gal - population_age) / tau) / tau
        axes[0].plot(population_age, weight / weight.sum() * len(weight), ls=style, color="k", label=rf"$\tau={tau}$")
    axes[0].set_xlabel("age of a stellar generation [Gyr]")
    axes[0].set_ylabel(r"relative weight $\psi(t_{\rm gal}-a)$")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    v_band = data.band(JOHNSON_V_ID)
    top = 0.0
    for tau, style in zip(SHOW_TAUS_GYR, STYLES):
        spectrum = exponential_sfr_spectrum(data.ssp, tau, t_gal)
        spectrum = spectrum / band_flux_value(data.wavelengths, spectrum, v_band) * band_flux_value(
            data.wavelengths, np.ones_like(spectrum), v_band
        )
        positive = spectrum > 0
        axes[1].loglog(data.wavelengths[positive], spectrum[positive], ls=style, color="k", label=rf"$\tau={tau}$")
        window = positive & (data.wavelengths > 1000) & (data.wavelengths < 3e4)
        top = max(top, float(spectrum[window].max()))
    axes[1].set_ylim(top * 1e-5, top * 3)
    axes[1].set_xlim(1000, 3e4)
    axes[1].set_xlabel(r"rest wavelength [Å]")
    axes[1].set_ylabel(r"$L_\lambda$, normalised in V")
    axes[1].legend(frameon=False, fontsize=7)
    if data.tau1 is not None:
        optical = (data.wavelengths > 3000) & (data.wavelengths < 10000)
        for age, style in zip(TAU1_CHECK_AGES_GYR, STYLES):
            index = int(np.argmin(np.abs(data.tau1.ages_yr - age * 1e9)))
            grid_age_gyr = data.tau1.ages_yr[index] / 1e9
            ours = exponential_sfr_spectrum(data.ssp, 1.0, grid_age_gyr)
            theirs = data.tau1.spectra[index]
            ratio = np.where(theirs > 0, ours / np.where(theirs > 0, theirs, 1.0), np.nan)
            axes[2].semilogx(
                data.wavelengths,
                ratio - 1.0,
                ls=style,
                color="k",
                lw=0.8,
                label=f"{data.tau1.ages_yr[index] / 1e9:.3g} Gyr",
            )
        axes[2].set_xlim(1000, 3e4)
        axes[2].set_xlabel(r"rest wavelength [Å]")
        axes[2].set_ylabel(r"exact / BC95 $\tau=1$ file $-\ 1$")
        axes[2].legend(frameon=False, fontsize=7, loc="upper right")
    for axis, tag in zip(axes, "abc"):
        axis.text(0.05, 0.9, f"({tag})", transform=axis.transAxes)
    save_figure(figure, output_dir, "f7_convolution")


def figure_tau_fit(data: Bc95FigureData, output_dir: Path, scan_points: int = 40) -> None:
    taus = np.geomspace(0.05, 100.0, scan_points)
    band_b, band_r = data.band(B_PHOTOGRAPHIC_ID), data.band(R_PHOTOGRAPHIC_ID)
    shown_types = (galaxy_type_by_name("E/S0"), galaxy_type_by_name("Scd"))
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for axis, galaxy_type in zip(axes, shown_types):
        for t_gal, style in zip(TAU_FIT_GALAXY_AGES_GYR, STYLES):
            colours = np.array(
                [
                    vega_colour_value(
                        data,
                        galaxy_spectrum(data.ssp, galaxy_type, tau, t_gal),
                        band_b,
                        band_r,
                    )
                    for tau in taus
                ]
            )
            axis.semilogx(taus, colours, ls=style, color="k", label=rf"$t_{{\rm gal}}={t_gal}$ Gyr")
        for other in GALAXY_TYPES:
            axis.axhline(other.target_br, color="0.65", lw=0.7)
            axis.text(taus[-1] * 0.95, other.target_br + 0.01, other.name, fontsize=6, color="0.4", ha="right")
        axis.set_title(f"{galaxy_type.name}" + (" (with dust)" if galaxy_type.has_dust else ""), fontsize=9)
        axis.set_xlabel(r"$\tau$ [Gyr]")
    axes[0].set_ylabel(r"model $(b-r)_{z=0}$ [Vega]")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    save_figure(figure, output_dir, "f8_tau_fit")


def figure_redshifted(data: Bc95FigureData, output_dir: Path) -> None:
    galaxy_type = galaxy_type_by_name("E/S0")
    spectrum = galaxy_spectrum(data.ssp, galaxy_type, 2.5, 13.0)
    band_r = data.band(R_PHOTOGRAPHIC_ID)
    figure, axis = plt.subplots(figsize=(7.0, 3.2))
    observed = np.geomspace(2000, 30000, 4000)
    for z, style in zip(REDSHIFTS_SHOWN, STYLES):
        shifted = np.interp(observed / (1 + z), data.wavelengths, spectrum, left=0, right=0) / (1 + z)
        axis.loglog(observed, shifted, ls=style, color="k", label=f"z = {z}")
    top = axis.get_ylim()[1]
    axis.fill_between(
        band_r.wavelengths_aa,
        0,
        band_r.transmission / band_r.transmission.max() * top,
        color="0.85",
        zorder=0,
        label=f"filter {R_PHOTOGRAPHIC_ID}",
    )
    axis.set_xlim(2000, 30000)
    axis.set_xlabel(r"observed wavelength [Å]")
    axis.set_ylabel(r"$L_\lambda(\lambda/(1+z))/(1+z)$")
    axis.legend(frameon=False, fontsize=7, ncol=2)
    save_figure(figure, output_dir, "f9_redshifted")


def figure_k_and_e(data: Bc95FigureData, output_dir: Path) -> None:
    cosmology = Cosmology(UPDATED)
    band = data.band(R_PHOTOGRAPHIC_ID)
    z_formation = cosmology.z_formation(K_E_TGAL_GYR)
    redshifts = np.linspace(0, min(3.0, z_formation - 0.05), 61)
    figure, axes = plt.subplots(1, len(K_E_TYPES), figsize=(7.2, 3.0), sharey=True)
    for axis, name in zip(axes, K_E_TYPES):
        galaxy_type = galaxy_type_by_name(name)
        tau = K_E_TAUS_GYR[name]
        today = galaxy_spectrum(data.ssp, galaxy_type, tau, K_E_TGAL_GYR)
        reference = band_flux_value(data.wavelengths, today, band)
        k_values, ke_values = [], []
        for z in redshifts:
            age = K_E_TGAL_GYR - float(cosmology.lookback_time(z))
            young = galaxy_spectrum(data.ssp, galaxy_type, tau, age)
            k_values.append(-2.5 * np.log10(band_flux_value(data.wavelengths, today, band, z) / reference))
            ke_values.append(-2.5 * np.log10(band_flux_value(data.wavelengths, young, band, z) / reference))
        k_values, ke_values = np.array(k_values), np.array(ke_values)
        axis.plot(redshifts, k_values, "k--", label="K")
        axis.plot(redshifts, ke_values - k_values, "k:", label="E")
        axis.plot(redshifts, ke_values, "k-", label="K + E")
        axis.axhline(0, color="0.7", lw=0.6)
        axis.set_title(rf"{name}, $\tau={tau}$ Gyr", fontsize=9)
        axis.set_xlabel("z")
    axes[0].set_ylabel(f"correction in filter {R_PHOTOGRAPHIC_ID} [mag]")
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(figure, output_dir, "f10_k_and_e")