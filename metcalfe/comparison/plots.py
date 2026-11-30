"""Figure: SWIRE counts against the four model versions and the transformed WHDF counts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {"L0": ("0.45", "--"), "LE": ("#b2182b", "--"), "P0": ("0.45", "-"), "PE": ("#b2182b", "-")}
LABEL = {"u": "U", "g": "g'", "r": "r'", "i": "i'"}


def save_comparison(result, path):
    bands = list(result["bands"])
    fig, axes = plt.subplots(2, len(bands), figsize=(3.0 * len(bands), 5.2), sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.06, "wspace": 0.28})
    for j, band in enumerate(bands):
        e = result["bands"][band]
        m = np.array(e["mag_0"]); n = np.array(e["n"]); s = np.array(e["n_err_total"]); sel = np.array(e["selected"])
        grid = np.array(e["model_grid"])
        top, bot = axes[0, j], axes[1, j]
        for v, (c, ls) in STYLE.items():
            top.plot(grid, np.log10(e["model_curves"][v]), ls, color=c, lw=1.1, label=v)
        ok = n > 0
        lo = np.log10(np.clip(n - s, 1e-3, None)); hi = np.log10(n + s)
        for mask_, face in ((sel & ok, "k"),):  # fitted (reliable) bins only
            top.errorbar(m[mask_], np.log10(n[mask_]), yerr=[np.log10(n[mask_]) - lo[mask_], hi[mask_] - np.log10(n[mask_])],
                         fmt="o", ms=3.5, mfc=face, mec="k", ecolor="k", elinewidth=0.8, capsize=0)
        w = e["whdf"]
        top.plot(w["m_ab"], np.log10(w["n"]), "s", ms=3.5, mfc="none", mec="#2166ac", label=f"WHDF {w['band_paper']}")
        top.set_title(LABEL[band]); top.set_xlim(17.5, 27); top.set_ylim(0.5, 5.8)
        for v, (c, ls) in STYLE.items():
            model_at = np.array(e["models"][v])
            r = np.log10(n[ok] / model_at[ok])
            bot.plot(m[ok][sel[ok]], r[sel[ok]], ls if False else "o", ms=2.5, color=c, alpha=0.9 if v.startswith("P") else 0.5)
        bot.axhline(0, color="k", lw=0.5); bot.set_ylim(-0.8, 0.8); bot.set_xlabel(f"{LABEL[band]} (AB, extinction-corrected)")
    axes[0, 0].set_ylabel(r"$\log_{10} N$ [0.5 mag$^{-1}$ deg$^{-2}$]"); axes[1, 0].set_ylabel(r"$\log_{10}$(data/model)")
    axes[0, 0].legend(fontsize=6.5, loc="upper left", frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
