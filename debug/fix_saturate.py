"""Re-estimate SATURATE for band mosaics written by the old percentile method.

Older bands.py runs set SATURATE to the image's 99.9th percentile ("estimated from
image high-percentile plateau"). For u that gave 57.2 although stars saturate near
12,000, so the mask blanked every bright star and calibrate had no usable stars.
This replaces it with the current star-peak pile-up estimate (pipeline.bands.headers).

Run from the repo root:

    python -m debug.fix_saturate            # report every band, change nothing
    python -m debug.fix_saturate u --write  # update mosaic_u.fits in place

Only the header changes; the old value is kept as SATOLD. Re-run the pipeline for
that band from detect afterwards (the mask depends on SATURATE).
"""

from __future__ import annotations

import sys

import numpy as np
from astropy.io import fits

from paths import list_band_mosaics
from pipeline.bands.headers import estimate_saturation

OLD_METHOD = "percentile"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    mosaics = list_band_mosaics()
    if args:
        mosaics = [m for m in mosaics if m.stem.removeprefix("mosaic_").lower() in {a.lower() for a in args}]
    if not mosaics:
        raise SystemExit("no matching band mosaics found")
    for path in mosaics:
        with fits.open(path) as hdul:
            header = hdul[0].header
            data = hdul[0].data.astype(float)
        old = header.get("SATURATE")
        comment = header.comments["SATURATE"] if "SATURATE" in header else ""
        new, n_peaks = estimate_saturation(data)
        old_style = OLD_METHOD in comment
        print(
            f"{path.name}: SATURATE {old} ('{comment}') -> star-peak estimate {new:.1f} "
            f"({n_peaks} peaks at or above); brightest pixel {np.nanmax(data):.1f}"
        )
        if not old_style:
            print("  not from the old percentile method: left unchanged")
            continue
        if not write:
            print("  would update (add --write to change the file)")
            continue
        with fits.open(path, mode="update") as hdul:
            h = hdul[0].header
            h["SATOLD"] = (old, "previous SATURATE (old percentile method)")
            h["SATURATE"] = (round(new, 1), "estimated from star-peak pile-up")
            h["HISTORY"] = "SATURATE re-estimated by debug/fix_saturate.py"
        print(f"  updated: SATURATE = {new:.1f} (old value kept as SATOLD)")


if __name__ == "__main__":
    main()
