"""Model counts at the data bins, chi^2 per band and version, and the WHDF counts transformed."""

from __future__ import annotations

import numpy as np
from scipy import stats

from metcalfe.comparison import config
from metcalfe.comparison.data import fit_selection, load_counts
from metcalfe.counts.model import build_config_model, load_inputs
from pipeline.counts import config as counts_config


def build_models():
    inputs = load_inputs()
    return {key: build_config_model(key, inputs) for key in {v[0] for v in config.VERSIONS.values()}}


def model_counts(models, version, band, centres_ab):
    key, mode, _ = config.VERSIONS[version]
    return models[key].integral(band, mode).per_bin_ab(np.asarray(centres_ab, float))


def chi_square(n_obs, n_model, sigma):
    resid = (n_obs - n_model) / sigma
    chi2 = float(np.sum(resid**2))
    dof = len(n_obs)
    return {"chi2": chi2, "dof": dof, "chi2_per_dof": chi2 / dof if dof else np.nan,
            "p": float(stats.chi2.sf(chi2, dof)) if dof else np.nan,
            "mean_log_ratio": float(np.mean(np.log10(n_obs / n_model))) if dof else np.nan}


def whdf_transformed(models, band, legacy_key="legacy"):
    """WHDF counts in the SWIRE band (AB): m_X = m_P + Delta(N), Delta from the model curves.

    Delta(N) is the horizontal offset between the model's counts in the SWIRE band and in the paper's
    band at the same count level, averaged over the evolving and non-evolving legacy models; half
    their difference is the uncertainty.
    """
    whdf_band = counts_config.WHDF_BAND_FOR[band]
    table = counts_config.METCALFE_WHDF[whdf_band]
    model = models[legacy_key]
    paper_band = config.PAPER_MODEL_BAND[whdf_band]
    grid = np.arange(14.0, 30.01, 0.05)
    offsets = []
    for mode in ("k", "ke"):
        log_x = np.log10(model.integral(band, mode).differential_ab(grid))
        log_p = np.log10(model.integral(paper_band, mode).differential_vega(grid))
        m_x = np.interp(np.log10(table[:, 1]), log_x, grid)
        m_p = np.interp(np.log10(table[:, 1]), log_p, grid)
        offsets.append(m_x - m_p)
    delta = 0.5 * (offsets[0] + offsets[1])
    return {"band_paper": whdf_band, "m_paper": table[:, 0].tolist(), "m_ab": (table[:, 0] + delta).tolist(),
            "n": table[:, 1].tolist(), "delta": delta.tolist(), "delta_err": (0.5 * np.abs(offsets[0] - offsets[1])).tolist()}


def run_comparison(bands=("u", "g", "r", "i")):
    models = build_models()
    result = {"versions": {k: v[2] for k, v in config.VERSIONS.items()}, "bands": {}}
    for band in bands:
        tab = load_counts(band)
        sel = fit_selection(tab)
        centres = np.asarray(tab["mag_0"], float)
        n = np.asarray(tab["n_per_deg2"], float)
        sig_total = np.asarray(tab["n_err_total"], float)
        sig_stat = np.asarray(tab["n_err_stat"], float)
        entry = {
            "mag_0": centres.tolist(), "n": n.tolist(), "n_err_total": sig_total.tolist(),
            "n_err_stat": sig_stat.tolist(), "n_err_zp": np.asarray(tab["n_err_zp"]).tolist(),
            "n_err_cv": np.asarray(tab["n_err_cv"]).tolist(), "selected": sel.tolist(),
            "completeness": np.asarray(tab["C_area_weighted"]).tolist(),
            "extinction_A": float(tab.meta["extinction_A"]), "zp_err": float(tab.meta["zp_err"]),
            "cv_C": float(tab.meta["cv_constraint_C_deg^-0.8"]), "area_deg2": float(tab.meta.get("area_deg2", np.nan)),
            "fit_range": [float(centres[sel].min() - 0.25), float(centres[sel].max() + 0.25)] if sel.any() else None,
            "models": {}, "chi2": {}, "chi2_stat_only": {},
        }
        for version in config.VERSIONS:
            model_n = model_counts(models, version, band, centres)
            entry["models"][version] = model_n.tolist()
            entry["chi2"][version] = chi_square(n[sel], model_n[sel], sig_total[sel])
            entry["chi2_stat_only"][version] = chi_square(n[sel], model_n[sel], sig_stat[sel])
        entry["model_grid"] = np.arange(16.0, 27.01, 0.25).tolist()
        entry["model_curves"] = {v: model_counts(models, v, band, entry["model_grid"]).tolist() for v in config.VERSIONS}
        entry["whdf"] = whdf_transformed(models, band)
        result["bands"][band] = entry
    return result
