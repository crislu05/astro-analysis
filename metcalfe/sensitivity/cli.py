"""CLI: python -m metcalfe.sensitivity (Stage 3, test 3.5)."""

from __future__ import annotations

import argparse
import json

from paths import METCALFE_RESULT_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sensitivity of the Metcalfe model counts (test 3.5).")
    parser.add_argument("--configs", nargs="*", default=["legacy", "updated"])
    args = parser.parse_args(argv)
    from metcalfe.sensitivity.plots import save_sensitivity
    from metcalfe.sensitivity.table import data_gap, markdown, run_sensitivity

    result = run_sensitivity(tuple(args.configs))
    out = METCALFE_RESULT_DIR
    out.mkdir(parents=True, exist_ok=True)
    gap = data_gap(out / "comparison.json")
    result["data_gap"] = gap
    (out / "sensitivity.json").write_text(json.dumps(result, indent=1))
    (out / "sensitivity.md").write_text(markdown(result, gap))
    save_sensitivity(result, out / "sensitivity.png")
    print(markdown(result, gap))
    print(f"wrote {out / 'sensitivity.json'}, sensitivity.md and sensitivity.png")


if __name__ == "__main__":
    main()
