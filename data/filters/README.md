# SWIRE passbands (Metcalfe Stage 2)

KPNO 4 m Mosaic-1 filter transmission curves from the SVO Filter Profile Service
(two columns: wavelength [A], transmission; filter only, no CCD or atmosphere).

| File | Band | Header FILTER | SVO id |
|------|------|---------------|--------|
| `KPNO_Mosaic.U.dat` | U | `U k1001` | KPNO/Mosaic.U |
| `KPNO_MOSAIC.g_sdss.dat` | g' | `g SDSS k1017` | KPNO/MOSAIC.g_sdss |
| `KPNO_MOSAIC.r_sdss.dat` | r' | `r SDSS 1018` | KPNO/MOSAIC.r_sdss |
| `KPNO_MOSAIC.i_sdss.dat` | i' | `i SDSS k1019` | KPNO/MOSAIC.i_sdss |

Download: `https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=<SVO id>`.
Optional CCD QE and atmosphere curves: set `CCD_QE_FILE` / `ATMOSPHERE_FILE` in
`metcalfe/passbands/config.py` and put the files here.
