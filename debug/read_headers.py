"""Print the FITS headers of the mosaics and archive tiles without loading pixel data.

Reads headers only (astropy ``fits.getheader``), so it is fast even for the 400 MB tiles.
Writes a small summary to result/headers/headers.json and the full headers as text files,
so they can be shared or checked without the images.

    # from repo root (required for -m; do not cd into debug/):
    python -m debug.read_headers
    python -m debug.read_headers mosaic_u.fits --full

    # or from anywhere:
    python debug/read_headers.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
import json
from pathlib import Path

from astropy.io import fits

from paths import DATA_DIR, RESULT_DIR

# Cards that identify the filter, detector and observing conditions (Stage 2 needs FILTER).
KEY_CARDS = (
    "FILTER", "FILTID", "FILTER1", "FILTER2", "FILTNAME", "BAND",
    "INSTRUME", "TELESCOP", "DETECTOR", "OBSERVAT",
    "EXPTIME", "AIRMASS", "DATE-OBS", "MJD-OBS",
    "MAGZPT", "MAGZRR", "GAIN", "SATURATE", "SEEING", "BUNIT",
    "NAXIS1", "NAXIS2", "CTYPE1", "CTYPE2", "CD1_1", "CD2_2", "CDELT1", "CDELT2",
    "SWIRE_BD", "SRCTILES",
)
OUT_DIR = RESULT_DIR / "headers"


def find_files(names: list[str]) -> list[Path]:
    if not names:
        return sorted(DATA_DIR.glob("*.fits"))
    files = []
    for name in names:
        path = Path(name)
        if not path.is_file():
            path = DATA_DIR / name
        if not path.is_file():
            raise SystemExit(f"not found: {name} (looked in . and {DATA_DIR})")
        files.append(path)
    return files


def read_one(path: Path) -> dict:
    """Key cards of every HDU that has them; headers only, no pixel data."""
    summary = {"file": str(path), "size_mb": round(path.stat().st_size / 1e6, 1), "hdus": []}
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        for index, hdu in enumerate(hdul):
            header = hdu.header
            cards = {key: header[key] for key in KEY_CARDS if key in header}
            filter_like = {
                key: header[key] for key in header
                if key and "FILT" in key.upper() and key not in cards
            }
            cards.update(filter_like)
            summary["hdus"].append({"index": index, "name": hdu.name, "n_cards": len(header), "cards": cards})
            text_path = OUT_DIR / f"{path.stem}_hdu{index}.txt"
            text_path.write_text(header.tostring(sep="\n", padding=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="FITS files (default: every *.fits in ../data)")
    parser.add_argument("--full", action="store_true", help="also print every header card")
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in find_files(args.files):
        summary = read_one(path)
        summaries.append(summary)
        print(f"\n{path.name}  ({summary['size_mb']} MB)")
        for hdu in summary["hdus"]:
            print(f"  HDU {hdu['index']} {hdu['name']}: {hdu['n_cards']} cards")
            for key, value in hdu["cards"].items():
                print(f"    {key:<9} = {value!r}")
            if args.full:
                print((OUT_DIR / f"{path.stem}_hdu{hdu['index']}.txt").read_text())

    out = OUT_DIR / "headers.json"
    out.write_text(json.dumps(summaries, indent=2, default=str))
    print(f"\nwrote {out} and full headers in {OUT_DIR}")


if __name__ == "__main__":
    main()
