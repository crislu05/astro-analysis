"""Load the system response of each SWIRE band; band statistics; AB minus Vega offsets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from metcalfe.passbands import config
from metcalfe.passbands.config import Passband
from metcalfe.stella_population.component_c.config import VEGA_FLUX_5556_CGS
from metcalfe.stella_population.photometry import Filter


def read_two_columns(path: Path):
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 2 or parts[0].startswith("#"):
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    table = np.array(rows)
    order = np.argsort(table[:, 0])
    return table[order, 0], table[order, 1]


def load_response(band: Passband, filter_dir: Path = config.FILTER_DIR,
                  qe_file=config.CCD_QE_FILE, atmosphere_file=config.ATMOSPHERE_FILE) -> Filter:
    """S(lambda) = T(lambda) x QE(lambda) x atmosphere(lambda); the last two only if given."""
    path = Path(filter_dir) / band.file
    if not path.is_file():
        raise FileNotFoundError(
            f"{band.label} filter curve not found: {path}. Download "
            f"https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id={band.svo_id}"
        )
    wavelengths, transmission = read_two_columns(path)
    response = np.clip(transmission, 0.0, None)
    for extra in (qe_file, atmosphere_file):
        if extra is not None:
            extra_w, extra_t = read_two_columns(Path(filter_dir) / extra)
            response = response * np.interp(wavelengths, extra_w, extra_t, left=0.0, right=0.0)
    return Filter(band.label, wavelengths, response)


def load_all(filter_dir: Path = config.FILTER_DIR) -> dict[str, Filter]:
    return {band.key: load_response(band, filter_dir) for band in config.SWIRE_PASSBANDS}


def missing_files(filter_dir: Path = config.FILTER_DIR) -> list[str]:
    return [
        f"{band.label}: {Path(filter_dir) / band.file}"
        for band in config.SWIRE_PASSBANDS
        if not (Path(filter_dir) / band.file).is_file()
    ]


def lambda_mean(band: Filter) -> float:
    """SVO lambda_mean = int lambda T dlambda / int T dlambda."""
    return float(np.trapezoid(band.wavelengths_aa * band.transmission, band.wavelengths_aa)
                 / np.trapezoid(band.transmission, band.wavelengths_aa))


def width_eff(band: Filter) -> float:
    """SVO W_eff = int T dlambda / max T."""
    return float(np.trapezoid(band.transmission, band.wavelengths_aa) / band.transmission.max())


def lambda_pivot(band: Filter) -> float:
    w, t = band.wavelengths_aa, band.transmission
    return float(np.sqrt(np.trapezoid(w * t, w) / np.trapezoid(t / w, w)))


def ab_magnitude(wavelengths_aa, f_lambda_cgs, band: Filter) -> float:
    """m_AB = -2.5 log10 <f_nu> - 48.60, <f_nu> = int f_nu S dnu/nu / int S dnu/nu."""
    w = band.wavelengths_aa
    f_lambda = np.interp(w, wavelengths_aa, f_lambda_cgs, left=0.0, right=0.0)
    f_nu = f_lambda * w**2 / config.SPEED_OF_LIGHT_AA_S
    mean_f_nu = np.trapezoid(f_nu * band.transmission / w, w) / np.trapezoid(band.transmission / w, w)
    return float(-2.5 * np.log10(mean_f_nu) + config.AB_MAG_OF_1_CGS)


def vega_in_cgs(vega):
    """The BC95 Kurucz Vega file is in arbitrary units: scale it to the measured monochromatic
    flux at 5556 A (VEGA_FLUX_5556_CGS, erg s^-1 cm^-2 A^-1)."""
    wavelengths, flux = vega
    scale = VEGA_FLUX_5556_CGS / float(np.interp(5556.0, wavelengths, flux))
    return wavelengths, flux * scale


def ab_minus_vega(band: Filter, vega) -> float:
    """m_AB - m_Vega for any source: Vega has m_Vega = 0, so this is Vega's AB magnitude."""
    wavelengths, flux = vega_in_cgs(vega)
    return ab_magnitude(wavelengths, flux, band)


def svo_ab_minus_vega(band: Passband) -> float:
    """The same offset from SVO's tabulated Vega flux density in the band."""
    return float(-2.5 * np.log10(band.svo_zp_nu_jy / config.AB_ZERO_POINT_JY))
