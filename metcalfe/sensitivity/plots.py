"""Figure: Delta log10 N at m_AB = 24 for each variant, grouped by band."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BAND_COLOURS = {"u": "#5e3c99", "g": "#1b9e77", "r": "#d95f02", "i": "#7f0000"}
REFERENCE_MAG = 24.0


def save_sensitivity(result, path, reference_mag=REFERENCE_MAG):
    mags = result["magnitudes_ab"]
    j = mags.index(reference_mag)
    panels = [(k, v) for k, e in result["configs"].items() for v in ("LE", "L0", "PE", "P0") if v in e["base"]]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 2.3 * len(panels)), sharey=False)
    axes = np.atleast_1d(axes)
    bands = result["bands"]
    width = 0.8 / len(bands)
    gap = result.get("data_gap") or {}
    for ax, (key, version) in zip(axes, panels):
        entry = result["configs"][key]
        variants = [v for v in entry["variants"] if v["key"] != "base"]
        x = np.arange(len(variants))
        for k, band in enumerate(bands):
            d = [entry["delta"][v["key"]][version][band][j] for v in variants]
            ax.bar(x + (k - (len(bands) - 1) / 2) * width, d, width, color=BAND_COLOURS[band], label=band)
            g = gap.get(band, {}).get(version, [None] * len(mags))[j]
            if g is not None:
                ax.axhline(g, color=BAND_COLOURS[band], lw=0.8, ls="--")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([v["label"] for v in variants], rotation=30, ha="right", fontsize=6.5)
        ax.set_ylabel(r"$\Delta\log_{10}N$")
        ax.set_title(f"{version} ({key}), $m_{{\\rm AB}}={reference_mag:g}$; dashed: data / base model",
                     fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
