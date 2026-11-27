"""CLI: BC95 data figures (F1–F10, PDF + PNG)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from metcalfe.figures.pipeline import generate_all_figures


def main(argv: list[str] | None = None) -> None:
    try:
        from paths import METCALFE_RESULT_DIR
    except ImportError:
        METCALFE_RESULT_DIR = Path("result/metcalfe")

    parser = argparse.ArgumentParser(
        description="Generate BC95 / Component C illustrative figures (F1–F10).",
    )
    parser.add_argument("--bc95-dir", type=Path, default=None, help="folder with BC95 .ised, FILTERBIN.RES, Vega")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=METCALFE_RESULT_DIR / "bc95_figures",
        help="write f1_*.pdf/png here",
    )
    args = parser.parse_args(argv)
    try:
        generate_all_figures(args.output_dir, args.bc95_dir)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
    print(f"Figures written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()