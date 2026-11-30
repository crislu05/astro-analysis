"""Quick look: our legacy model against the Metcalfe et al. (2001) model curves (figs 10 to 13).

Paper bands approximated by BC95 filters: U = Buser U (12), B = Buser B3 (14), R = Cousins R (84),
I = Cousins I (85). Our Salpeter early types are expected to differ for the evolving curves.
    python -m debug.metcalfe_paper_compare
"""

import json
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metcalfe.counts.model import build_config_model, load_inputs  # noqa: E402
from metcalfe.passbands import response  # noqa: E402
from metcalfe.stella_population.data_paths import default_bc95_paths  # noqa: E402
from metcalfe.stella_population.filters import read_filterbin  # noqa: E402
from paths import REPO_DATA_DIR, RESULT_DIR  # noqa: E402

BC95_IDS = {"U": 12, "B": 14, "R": 84, "I": 85}


def main():
    inputs = load_inputs()
    library = read_filterbin(default_bc95_paths().filterbin)
    passbands, offsets = dict(inputs.passbands), dict(inputs.ab_minus_vega)
    for key, index in BC95_IDS.items():
        passbands[key] = library.filter(index)
        offsets[key] = response.ab_minus_vega(passbands[key], inputs.bands.vega)
    model = build_config_model("legacy", replace(inputs, passbands=passbands, ab_minus_vega=offsets))
    paper = json.loads((REPO_DATA_DIR / "metcalfe2001" / "model_counts_fig10_13.json").read_text())["bands"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
    for j, band in enumerate(BC95_IDS):
        for mode, label, colour in (("k", "No evoln q0=0.05", "0.3"), ("ke", "Evoln q0=0.05", "#b2182b")):
            curve = paper[band]["models"][label]
            m, y = np.array(curve["m"]), np.array(curve["log10N"])
            ours = np.log10(model.integral(band, mode).per_bin_ab(m + offsets[band]))
            axes[0, j].plot(m, y, color=colour, lw=1.2, label=f"paper: {label}")
            axes[0, j].plot(m, ours, "--", color=colour, lw=1.0, label="ours (Salpeter)")
            axes[1, j].plot(m, ours - y, color=colour, lw=1.0)
            d = ours - y
            print(f"{band} {label:18} ours - paper [dex]: " + " ".join(f"m{mm:g} {np.interp(mm, m, d):+.2f}" for mm in (18, 20, 22, 24, 26)))
        axes[0, j].set_title(band)
        axes[1, j].axhline(0, color="k", lw=0.5)
        axes[1, j].set_xlabel(f"{band} (Vega)")
        axes[1, j].set_ylim(-0.4, 0.7)
    axes[0, 0].set_ylabel("log10 N per 0.5 mag per deg2")
    axes[1, 0].set_ylabel("ours - paper")
    axes[0, 0].legend(fontsize=6)
    out = RESULT_DIR / "metcalfe" / "paper_compare.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
