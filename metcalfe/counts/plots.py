"""Figures of the Stage 2 model: passbands, [K+E] in every band, counts in every band."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metcalfe.counts import config  # noqa: E402

COLOURS = {"U": "0.2", "B": "0.45", "R": "0.6", "I": "0.75", "u": "#6a3d9a", "g": "#1b7837", "r": "#d6604d", "i": "#8c510a"}
TYPE_COLOURS = {"E/S0": "#b2182b", "Sab": "#ef8a62", "Sbc": "#2166ac", "Scd": "#67a9cf", "Sdm": "#1b7837"}


def save_passbands(inputs, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for key, band in inputs.passbands.items():
        t = band.transmission / band.transmission.max()
        ax.plot(band.wavelengths_aa, t, color=COLOURS[key], lw=1.2 if key in config.SWIRE_BANDS else 0.9,
                ls="-" if key in config.SWIRE_BANDS else "--", label=key)
    ax.set_xlabel(r"$\lambda$ [$\AA$]")
    ax.set_ylabel("normalised response")
    ax.set_xlim(3000, 9000)
    ax.legend(fontsize=8, ncol=6, loc="upper center", frameon=False)
    ax.set_ylim(0, 1.25)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_ke(model, path, z_max=4.0):
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.8), sharey=True)
    grid = model.grid
    for ax, band in zip(axes, config.SWIRE_BANDS):
        j = grid.band_names.index(band)
        for i, name in ((0, "E/S0"), (2, "Sbc")):
            ax.plot(grid.redshifts, grid.k_plus_e[i, j], color=TYPE_COLOURS[name], lw=1.1, label=f"{name} [K+E]")
            ax.plot(grid.redshifts, grid.k_only[i, j], color=TYPE_COLOURS[name], lw=0.9, ls="--", label=f"{name} K")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xlim(0, z_max)
        ax.set_title(band, fontsize=10)
        ax.set_xlabel("$z$")
    axes[0].set_ylabel("correction [mag]")
    axes[0].set_ylim(-5, 7)
    axes[-1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_counts(models, path, centres=config.MAG_GRID_AB):
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), sharey=True)
    styles = {"legacy": "-", "updated": "--", "updated_tgal_12p5": ":"}
    for ax, band in zip(axes, config.SWIRE_BANDS):
        for model in models:
            ax.plot(centres, np.log10(model.integral(band, "ke").per_bin_ab(centres)), styles.get(model.key, "-"),
                    color=COLOURS[band], lw=1.1, label=f"{model.key}, evolving")
            ax.plot(centres, np.log10(model.integral(band, "k").per_bin_ab(centres)), styles.get(model.key, "-"),
                    color="0.55", lw=0.8, label=f"{model.key}, no evolution")
        ax.set_title(band, fontsize=10)
        ax.set_xlabel(r"$m_{\rm AB}$")
        ax.set_xlim(14, 28)
    axes[0].set_ylabel(r"$\log_{10} N$ [0.5 mag$^{-1}$ deg$^{-2}$]")
    axes[0].legend(fontsize=6, frameon=False, loc="upper left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
