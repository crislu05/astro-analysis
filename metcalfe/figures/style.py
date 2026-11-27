"""Matplotlib style and save helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from metcalfe.figures.config import SAVE_DPI


def use_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def save_figure(figure, output_dir: Path, stem: str) -> None:
    figure.tight_layout()
    for suffix in (".pdf", ".png"):
        figure.savefig(output_dir / f"{stem}{suffix}", dpi=SAVE_DPI)
    plt.close(figure)


def age_label(age_yr: float) -> str:
    return f"{age_yr / 1e6:.3g} Myr" if age_yr < 1e9 else f"{age_yr / 1e9:.3g} Gyr"