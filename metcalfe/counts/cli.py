"""CLI: Stage 2 count model in the paper and SWIRE bands."""

from __future__ import annotations

import argparse
import sys

from paths import METCALFE_RESULT_DIR

from metcalfe.counts import config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Metcalfe evolving counts in U, g', r', i' (Stage 2).")
    parser.add_argument("--configs", nargs="*", default=list(config.COUNT_CONFIGS), choices=list(config.COUNT_CONFIGS))
    parser.add_argument("--validate-only", action="store_true", help="run the checks only")
    parser.add_argument("--no-validate", action="store_true", help="skip the checks")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    from metcalfe.counts.model import build_config_model, load_inputs
    from metcalfe.counts.summary import print_summary, write_outputs
    from metcalfe.counts.validate import run_validation

    passed = True
    if not args.no_validate:
        passed = run_validation(tuple(args.configs))
    if args.validate_only:
        sys.exit(0 if passed else 1)

    out_dir = METCALFE_RESULT_DIR
    inputs = load_inputs()
    models = [build_config_model(key, inputs) for key in args.configs]
    for model in models:
        print_summary(model)
        print(f"  wrote {write_outputs(model, out_dir)}")
    if not args.no_plots:
        from metcalfe.counts import plots

        plots.save_passbands(inputs, out_dir / "counts_passbands.png")
        plots.save_ke(models[0], out_dir / f"counts_kegrid_{models[0].key}.png")
        plots.save_counts(models, out_dir / "counts_model_swire.png")
        print(f"  figures in {out_dir}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
