#!/usr/bin/env python
"""Cut-by-cut comparison of an xsec_analyzer selection run on the real twin and on the surrogate twin.

    python scripts/evaluate/compare_selection.py real_out.root surrogate_out.root   # CC1muNp0pi by default
    python scripts/evaluate/compare_selection.py real_out.root surrogate_out.root --sel CC1muNp0pi

Both inputs are ProcessNTuples outputs (stv_tree) for the same events, so the truth (and the signal definition) is
identical and every difference comes from the reconstruction side. Prints, after each cut (cumulative, in the order
given below): events passing, efficiency and purity for real vs surrogate.
"""
import argparse

import numpy as np
import uproot

CUTS = {"CC1muNp0pi": ["reco_vertex_in_FV", "pfp_starts_in_PCV", "topo_cut_passed", "has_muon_candidate", "nu_mu_cc",
                       "no_reco_showers", "muon_passed_mom_cuts", "muon_contained", "muon_quality_ok", "has_p_candidate",
                       "passed_proton_pid_cut", "protons_contained", "lead_p_passed_mom_cuts", "cosmic_ip_cut_passed",
                       "Selected"]}

ap = argparse.ArgumentParser()
ap.add_argument("real"); ap.add_argument("surrogate"); ap.add_argument("--sel", default="CC1muNp0pi")
a = ap.parse_args()
cuts = CUTS.get(a.sel, ["Selected"])
D = {k: uproot.open(f)["stv_tree"].arrays([f"{a.sel}_{c}" for c in cuts] + [f"{a.sel}_MC_Signal"], library="np")
     for k, f in (("real", a.real), ("sur", a.surrogate))}
sig = D["real"][f"{a.sel}_MC_Signal"].astype(bool)
if not np.array_equal(sig, D["sur"][f"{a.sel}_MC_Signal"].astype(bool)):
    print("warning: the signal definitions differ event by event; are these really the same events?")
print(f"{a.sel}: {len(sig)} events, {sig.sum()} signal\n")
print(f"{'cut (cumulative)':26s} {'n real':>8s} {'n sur':>8s} {'ratio':>6s}   {'eff real / sur':>15s}   {'purity real / sur':>17s}")
cum = {k: np.ones(len(sig), bool) for k in D}
for c in cuts:
    for k in D:
        cum[k] &= D[k][f"{a.sel}_{c}"].astype(bool)
    n = {k: int(cum[k].sum()) for k in D}
    eff = {k: (cum[k] & sig).sum() / max(1, sig.sum()) for k in D}
    pur = {k: (cum[k] & sig).sum() / max(1, n[k]) for k in D}
    print(f"{c:26s} {n['real']:8d} {n['sur']:8d} {n['sur'] / max(1, n['real']):6.2f}   "
          f"{eff['real']:.3f} / {eff['sur']:.3f}    {pur['real']:.3f} / {pur['sur']:.3f}")
