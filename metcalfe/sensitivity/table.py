"""Run every variant and tabulate Delta log10 N against the base model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from metcalfe.counts.model import build_config_model, load_inputs
from metcalfe.sensitivity import config
from metcalfe.sensitivity.model import build_variant, counts

VERSION_NAMES = {("legacy", "ke"): "LE", ("legacy", "k"): "L0", ("updated", "ke"): "PE", ("updated", "k"): "P0"}


def run_sensitivity(config_keys=("legacy", "updated"), dz=None):
    """Returns {config: {"variants": [...], "z_formation": {...}, "tau": {...},
    "base": {version: {band: [N]}}, "delta": {variant: {version: {band: [dlogN]}}}}}."""
    inputs = load_inputs()
    kwargs = {} if dz is None else {"dz": dz}
    result = {"magnitudes_ab": list(config.MAGNITUDES_AB), "bands": list(config.BANDS), "configs": {}}
    for key in config_keys:
        base_model = build_config_model(key, inputs, **kwargs)
        entry = {"variants": [], "z_formation": {}, "tau": {}, "base": {}, "delta": {}}
        base_counts = None
        for variant in config.VARIANTS[key]:
            model = build_variant(key, variant, base_model, inputs, **kwargs)
            table = {
                VERSION_NAMES[(key, evo)]: {band: counts(model, band, evo) for band in config.BANDS}
                for evo in config.EVOLUTION
            }
            if variant.key == "base":
                base_counts = table
                entry["base"] = {v: {b: n.tolist() for b, n in t.items()} for v, t in table.items()}
            entry["variants"].append({"key": variant.key, "parameter": variant.parameter, "label": variant.label})
            entry["z_formation"][variant.key] = model.z_formation
            entry["tau"][variant.key] = {n: model.type_models[n].tau_gyr for n in ("E/S0", "Sbc")}
            entry["delta"][variant.key] = {
                v: {b: np.log10(t[b] / base_counts[v][b]).tolist() for b in t} for v, t in table.items()
            }
        result["configs"][key] = entry
    return result


def data_gap(comparison_path, magnitudes_ab=config.MAGNITUDES_AB):
    """log10(data / model) at the table magnitudes from the Stage 5 comparison, where measured."""
    path = Path(comparison_path)
    if not path.exists():
        return None
    comparison = json.loads(path.read_text())
    gap = {}
    for band, e in comparison["bands"].items():
        m = np.array(e["mag_0"])
        selected = np.array(e["selected"], dtype=bool)
        gap[band] = {}
        for version, model in e["models"].items():
            ratio = np.log10(np.array(e["n"])[selected] / np.array(model)[selected])
            ms = m[selected]
            gap[band][version] = [
                float(np.interp(mag, ms, ratio)) if ms.min() - 0.3 <= mag <= ms.max() + 0.3 else None
                for mag in magnitudes_ab
            ]
    return gap


def markdown(result, gap=None):
    mags = result["magnitudes_ab"]
    lines = ["# Sensitivity of the model counts (Stage 3, test 3.5)", "",
             "Delta log10 N [dex] of each variant against the base model, at AB magnitudes "
             + ", ".join(f"{m:g}" for m in mags) + ". One setting is changed at a time; tau is held at the base "
             "values except where stated. Salpeter IMF for every type unless the IMF row says otherwise.", ""]
    for key, entry in result["configs"].items():
        for evo_version in (v for v in ("LE", "L0", "PE", "P0") if v in entry["base"]):
            lines += [f"## {evo_version} ({key})", ""]
            header = "| variant | z_f | " + " | ".join(f"{b} {m:g}" for b in result["bands"] for m in mags) + " |"
            lines += [header, "|" + "---|" * (2 + len(result["bands"]) * len(mags))]
            for v in entry["variants"]:
                d = entry["delta"][v["key"]][evo_version]
                cells = [f"{x:+.3f}" for b in result["bands"] for x in d[b]]
                lines.append(f"| {v['label']} | {entry['z_formation'][v['key']]:.2f} | " + " | ".join(cells) + " |")
            if gap:
                cells = []
                for b in result["bands"]:
                    values = gap.get(b, {}).get(evo_version, [None] * len(mags))
                    cells += ["" if x is None else f"{x:+.3f}" for x in values]
                lines.append("| **data / base model** |  | " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["Base tau [Gyr]: " + "; ".join(
        f"{k}: E/S0 {e['tau']['base']['E/S0']:.2f}, Sbc {e['tau']['base']['Sbc']:.2f}"
        for k, e in result["configs"].items()), ""]
    return "\n".join(lines)
