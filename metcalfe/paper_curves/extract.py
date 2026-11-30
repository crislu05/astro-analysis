"""Extract the model count curves from the Metcalfe et al. (2001) figures 10 to 13.

The arXiv source (astro-ph/0010153) contains the figures as SuperMongo PostScript. Each model curve
is a polyline with its own dash pattern, so its coordinates can be read exactly. Axes are calibrated
from the major tick marks; where the tick labels are stored as text (figs 12, 13) the calibration is
checked against them.

    python -m metcalfe.paper_curves.extract path/to/arXiv-astro-ph0010153v1.tar.gz

Writes data/metcalfe2001/model_counts_fig10_13.json: per band, per model, m (Vega) and log10 N
(galaxies per 0.5 mag per deg^2). The two curves drawn with hand-made dashes ("Evoln q0=0.5,
alpha=-1.75" and "Evoln lambda") are not extracted.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from metcalfe.paper_curves.psparse import parse
from paths import REPO_DATA_DIR

OUT = REPO_DATA_DIR / "metcalfe2001" / "model_counts_fig10_13.json"
FIGURES = {"U": "nmfig10.ps", "B": "nmfig11.ps", "R": "nmfig12.ps", "I": "nmfig13.ps"}
# Paper's photometric systems: u_ccd ~ U, b_ccd = B - 0.012(B - R), r_ccd = R (Cousins), i_ccd = I (Cousins)
# Left frame edge (mag) and value of the lowest major y tick, read from the printed figures.
AXES = {"nmfig10.ps": (15.0, 1.0), "nmfig11.ps": (15.0, 0.1), "nmfig12.ps": (14.0, 1.0), "nmfig13.ps": (14.0, 1.0)}
MAG_PER_UNIT = 2.0 / 238.33  # 2 mag between major x ticks
# Legend, identical in all four figures (dash pattern -> model)
MODELS = {
    (): "No evoln q0=0.05",
    (80.0, 24.0): "No evoln q0=0.5",
    (32.0, 24.0): "Evoln q0=0.05",
    (6.0, 12.0): "Evoln q0=0.5",
    (6.0, 12.0, 32.0, 12.0): "Evoln q0=0.5 dE",
}


def frame(paths):
    horiz = [p for p in paths if len(p["pts"]) == 2 and not p["dash"] and abs(p["pts"][0][1] - p["pts"][1][1]) < 0.5]
    longest = max(abs(p["pts"][1][0] - p["pts"][0][0]) for p in horiz)
    box = [p for p in horiz if abs(abs(p["pts"][1][0] - p["pts"][0][0]) - longest) < 1]
    xs = [q[0] for p in box for q in p["pts"]]
    ys = [p["pts"][0][1] for p in box]
    return min(xs), max(xs), min(ys), max(ys)


def calibration(paths, box, name):
    x0, _, _, _ = box
    major_y = sorted({round(p["pts"][0][1]) for p in paths if len(p["pts"]) == 2 and abs(p["pts"][0][0] - x0) < 1
                      and abs(p["pts"][0][1] - p["pts"][1][1]) < 0.5 and abs(abs(p["pts"][1][0] - p["pts"][0][0]) - 34) < 1})
    left, lowest = AXES[name]
    xa = MAG_PER_UNIT
    ya = 1.0 / float(np.mean(np.diff(major_y)))
    return xa, left - xa * x0, ya, np.log10(lowest) - ya * major_y[0]


def label_check(texts, box, cal):
    """Largest offset of the printed tick labels from the calibration (figs 12, 13)."""
    xa, xb, ya, yb = cal
    dx = [abs(((float(t) - xb) / xa - 15.5 * len(t)) - pos[0]) * xa for t, pos in texts if pos[1] < box[2]]
    dy = [abs(((np.log10(float(t)) - yb) / ya - 27) - pos[1]) * ya for t, pos in texts if pos[0] < box[0] and pos[1] > box[2]]
    return (max(dx), max(dy)) if dx and dy else None


def model_curves(paths, box):
    x0, x1, y0, y1 = box
    out = {}
    for p in paths:
        xs = [q[0] for q in p["pts"]]
        if p["dash"] in MODELS and len(p["pts"]) > 10 and min(xs) - x0 < 5 and max(xs) - min(xs) > 0.8 * (x1 - x0) \
                and all(y0 - 1 <= q[1] <= y1 + 1 for q in p["pts"]):
            if MODELS[p["dash"]] in out:
                raise ValueError(f"two curves with dash {p['dash']}")
            out[MODELS[p["dash"]]] = np.array(p["pts"])
    return out


def extract(source_dir: Path) -> dict:
    result = {"source": "Metcalfe et al. 2001, MNRAS 323, 795; arXiv:astro-ph/0010153 v1 figures 10-13",
              "units": "m in the paper's Vega bands (u_ccd, b_ccd, r_ccd, i_ccd); log10 N per 0.5 mag per deg^2",
              "bands": {}}
    for band, name in FIGURES.items():
        paths, texts = parse(source_dir / name)
        box = frame(paths)
        cal = calibration(paths, box, name)
        check = label_check(texts, box, cal)
        curves = {}
        for model, pts in model_curves(paths, box).items():
            m = cal[0] * pts[:, 0] + cal[1]
            log_n = cal[2] * pts[:, 1] + cal[3]
            order = np.argsort(m)
            curves[model] = {"m": np.round(m[order], 4).tolist(), "log10N": np.round(log_n[order], 4).tolist()}
        result["bands"][band] = {"figure": name, "label_check_mag_dex": check, "models": curves}
        print(f"{band} ({name}): {len(curves)} curves" + (f", labels within {check[0]:.3f} mag, {check[1]:.4f} dex" if check else ""))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="arXiv source .tar.gz or a folder with nmfig10-13.ps")
    args = parser.parse_args(argv)
    source = Path(args.source)
    with tempfile.TemporaryDirectory() as tmp:
        if source.is_file():
            with tarfile.open(source) as tar:
                members = [m for m in tar.getmembers() if m.name in FIGURES.values()]
                tar.extractall(tmp, members=members, filter="data")
            source = Path(tmp)
        result = extract(source)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
