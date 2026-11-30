"""Test: is the Salpeter IMF for E/S0 and Sab the cause of the bump in the evolving counts?

Approximate x = 3 IMF: each SSP age is reweighted by m_to(t)^-(3 - 1.35), with the turnoff mass
m_to = (t / 10 Gyr)^(-1/2.5) Msun. This assumes the light at each age comes from stars near the
turnoff, a test approximation, not a replacement for a real x = 3 SSP. Run: python -m debug.metcalfe_imf_test
"""
import numpy as np
from dataclasses import replace
from metcalfe.counts.model import build_config_model, load_inputs
from metcalfe.counts.integral import CountIntegral
from metcalfe.stella_population.component_c.config import GALAXY_TYPES, Bands, JOHNSON_V_ID, JOHNSON_K_ID
from metcalfe.stella_population.component_c.spectrum import galaxy_spectrum
from metcalfe.stella_population.photometry import band_flux, vega_colour
from metcalfe.stella_population.filters import read_filterbin
from metcalfe.stella_population.data_paths import default_bc95_paths
from scipy.optimize import brentq

from debug.metcalfe_bump_audit import bump, M_FINE

inp=load_inputs(); ssp=inp.ssp
X_SALP=1.35
def turnoff_mass(age_gyr): return np.clip((np.maximum(age_gyr,1e-6)/10.0)**(-1/2.5),0.08,125.0)
def reweighted(x_new):
    w=turnoff_mass(ssp.ages_gyr)**(-(x_new-X_SALP))
    return replace(ssp, spectra=ssp.spectra*w[:,None])
lib=read_filterbin(default_bc95_paths().filterbin); V=lib.filter(JOHNSON_V_ID); K=lib.filter(JOHNSON_K_ID)
E=GALAXY_TYPES[0]
def fit_tau(s,t_gal,target=1.59):
    f=lambda lt: vega_colour(s.wavelengths_aa,galaxy_spectrum(s,E,np.exp(lt),t_gal,False),inp.bands.b,inp.bands.r,inp.bands.vega)-target
    try: return float(np.exp(brentq(f,np.log(0.05),np.log(100))))
    except ValueError: return None
for name,s in (("Salpeter",ssp),("x=3 (turnoff reweight)",reweighted(3.0))):
    vk=vega_colour(s.wavelengths_aa,galaxy_spectrum(s,E,2.5,16.0,False),V,K,inp.bands.vega)
    print(f"{name}: E/S0 tau=2.5, 16 Gyr rest V-K = {vk:.2f};  tau fit 16 Gyr {fit_tau(s,16.0)}, 13 Gyr {fit_tau(s,13.0)}")

def ke(s, model, tau, band, gtype):
    w=s.wavelengths_aa; z=model.grid.redshifts
    today=galaxy_spectrum(s,gtype,tau,model.t_gal_gyr,True); ref=band_flux(w,today,band,0)
    out=np.full(len(z),np.inf)
    for k,zz in enumerate(z):
        age=model.t_gal_gyr-float(model.cosmology.lookback_time(zz))
        if age<0.01: continue
        out[k]=-2.5*np.log10(band_flux(w,galaxy_spectrum(s,gtype,tau,age,True),band,zz)/ref)
    return out
s3=reweighted(3.0)
for key in ("legacy","updated"):
    M=build_config_model(key)
    for band in "ugri":
        base=M.band_model(band); corr=base.corrections.copy()
        res={}
        for label,tau in (("x=3, tau 2.5",2.5),):
            row=ke(s3,M,tau,inp.passbands[band],E)
            c=corr.copy(); c[0]=row; c[1]=row
            res[label]=CountIntegral(replace(base,corrections=c)).per_bin_ab(M_FINE)
        res["Salpeter as built"]=M.integral(band).per_bin_ab(M_FINE)
        for l,n in res.items():
            b,where=bump(n); print(f"{key:8} {band} {l:18} bump {b:+.2f} at {where:.2f}  logN(20.25,22.25,24.25)={np.round(np.log10(np.interp([20.25,22.25,24.25],M_FINE,n)),2)}")
    j=M.grid.band_names.index('r'); z=M.grid.redshifts
    row=ke(s3,M,2.5,inp.passbands['r'],E)
    print(key,'E/S0 r [K+E] Salpeter vs x=3 at z=1,2,3,4:',[ (round(M.grid.k_plus_e[0,j,np.argmin(abs(z-q))],2), round(row[np.argmin(abs(z-q))],2)) for q in (1,2,3,4)])
