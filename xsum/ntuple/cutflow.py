"""The nu_mu CC selection of xsec_analyzer's CC1muNp0pi (its sel_nu_mu_cc stage), applied cut by cut to decoded
events, so the surrogate sits exactly the same exam as the full simulation.

Cut values come straight from xsec_analyzer (include/XSecAnalyzer/Constants.hh, src/selections/CC1muNp0pi.cxx). Two
cuts are missing on purpose: the CRT (Run 1 predates it) and CosmicIP (CC1muNp0pi computes it but does not apply it at
this stage).
"""
from __future__ import annotations

import numpy as np

from .dataset import NT_PFP_FIELDS as F

FV = ((21.5, 234.85), (-95.0, 95.0), (21.5, 966.8))          # reconstructed and true vertex
PCV = ((10.0, 246.35), (-106.5, 106.5), (10.0, 1026.8))      # PFParticle start points
TOPO_SCORE_CUT = 0.1
MUON_TRACK_SCORE_CUT, MUON_VTX_DISTANCE_CUT, MUON_LENGTH_CUT, MUON_PID_CUT = 0.8, 4.0, 10.0, 0.2
CUTS = ["reconstructed event", "vertex in FV", "starts contained", "topological score", "muon candidate"]


def inside(xyz, box):
    """Strictly inside. NaN (a missing point) counts as outside, just as xsec_analyzer's sentinel does."""
    x = np.asarray(xyz)
    return np.all([(x[..., i] > lo) & (x[..., i] < hi) for i, (lo, hi) in enumerate(box)], axis=0)


def numu_cc_signal(is_cc, nu_pdg, true_vtx):
    return np.asarray(is_cc) & (np.asarray(nu_pdg) == 14) & inside(true_vtx, FV)


def numu_cc_cuts(has_slice, reco_vtx, topo, P, pmask):
    """Cumulative pass flags [n_events, len(CUTS)] from the decoded event and PFParticle records (raw NT_PFP_FIELDS)."""
    col = lambda f: P[..., F.index(f)]
    prim = pmask & (col("generation") == 2)
    start = reco_vtx[:, None, :] + np.stack([col("trk_start_dx"), col("trk_start_dy"), col("trk_start_dz")], -1)
    contained = np.all(~prim | inside(start, PCV), axis=1)
    with np.errstate(invalid="ignore"):
        cand = (prim & (col("trk_score") > MUON_TRACK_SCORE_CUT) & (col("trk_distance") < MUON_VTX_DISTANCE_CUT)
                & (col("trk_len") > MUON_LENGTH_CUT) & (col("trk_llr_pid_score") > MUON_PID_CUT)).any(1)
        steps = [np.asarray(has_slice, bool), inside(reco_vtx, FV), contained, np.nan_to_num(topo) > TOPO_SCORE_CUT, cand]
    return np.cumprod(np.stack(steps, 1), axis=1).astype(bool)


def efficiency_purity(passed, signal):
    """Per cut: efficiency (of all signal events), purity (of the selected), with binomial errors and the counts."""
    out = []
    n_sig = max(1, int(signal.sum()))
    for k, name in enumerate(CUTS):
        sel = passed[:, k]; n_sel = int(sel.sum()); n_ss = int((sel & signal).sum())
        eff = n_ss / n_sig; pur = n_ss / max(1, n_sel)
        out.append({"cut": name, "n_selected": n_sel, "n_signal_selected": n_ss, "efficiency": eff, "purity": pur,
                    "efficiency_err": float(np.sqrt(eff * (1 - eff) / n_sig)), "purity_err": float(np.sqrt(pur * (1 - pur) / max(1, n_sel)))})
    return out
