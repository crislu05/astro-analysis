"""CLI: python -m metcalfe.comparison (Stage 5)."""

from __future__ import annotations

import argparse
import json

from paths import METCALFE_RESULT_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description="Metcalfe model against the SWIRE number counts (Stage 5).")
    parser.add_argument("--bands", nargs="*", default=["u", "g", "r", "i"])
    args = parser.parse_args(argv)
    from metcalfe.comparison.compare import run_comparison
    from metcalfe.comparison.plots import save_comparison

    result = run_comparison(tuple(args.bands))
    out = METCALFE_RESULT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=1))
    save_comparison(result, out / "comparison.png")
    print(f"{'band':<5}{'fit range':>14}  " + "  ".join(f"{v:>16}" for v in result["versions"]))
    for band, e in result["bands"].items():
        cells = [f"{e['chi2'][v]['chi2']:7.1f}/{e['chi2'][v]['dof']:<3d}({e['chi2'][v]['mean_log_ratio']:+.2f})" for v in result["versions"]]
        rng = e["fit_range"]
        print(f"{band:<5}{rng[0]:>7.2f}-{rng[1]:<6.2f}  " + "  ".join(f"{c:>16}" for c in cells))
    print("chi2/dof (mean log10 data/model); Salpeter IMF for every type (stated deviation)")
    print(f"wrote {out / 'comparison.json'} and {out / 'comparison.png'}")


if __name__ == "__main__":
    main()
