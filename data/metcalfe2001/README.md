# Metcalfe et al. (2001) model count curves

`model_counts_fig10_13.json`: the model curves of figures 10 (U), 11 (B), 12 (R) and 13 (I) of
Metcalfe et al. 2001, MNRAS 323, 795, read exactly from the SuperMongo PostScript in the arXiv
source (astro-ph/0010153 v1) with `python -m metcalfe.paper_curves.extract <tar.gz>`.

- Magnitudes are the paper's Vega CCD bands: u_ccd ~ U, b_ccd = B - 0.012(B - R), r_ccd = R,
  i_ccd = I (Kron-Cousins). Counts are log10 N per 0.5 mag per deg^2.
- Axis calibration from the tick marks; checked against the printed labels in figs 12 and 13
  (within 0.008 mag and 0.003 dex).
- Curves: No evoln q0=0.05, No evoln q0=0.5, Evoln q0=0.05, Evoln q0=0.5, Evoln q0=0.5 dE.
  "Evoln q0=0.5, alpha=-1.75" and "Evoln lambda" are drawn with hand-made dashes and are not
  extracted.
