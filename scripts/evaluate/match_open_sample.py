#!/usr/bin/env python
"""Are the NTuple events the open-sample events? Worth knowing before comparing anything with anything.

Matches by (run, subrun, event) and compares what both record.

    python scripts/evaluate/match_open_sample.py --ntuple data/ntuple/run1_part1 [data/ntuple/run1_part2] \
        --open data/slim/BNB_All_NoWire_00 [more open stems] [--out reports/match.json]

Truth (the same simulated event): neutrino PDG, energy and vertex must agree to float precision.
Reconstruction (the same reconstruction): slice found, Pandora's neutrino score vs the topological score, the PFParticle
count, and the reconstructed vertex. The open HDF5 stores the vertex without the space-charge correction and the NTuple
with it, so that one is compared loosely (median distance) rather than to the last decimal.
"""
import argparse
import json
import pathlib
import sys

import awkward as ak
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.ntuple.dataset import clean  # noqa: E402


def key(r, s, e):
    return (np.asarray(r, np.int64) << 40) | (np.asarray(s, np.int64) << 20) | np.asarray(e, np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ntuple", nargs="+", required=True); ap.add_argument("--open", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cols = ["run", "sub", "evt", "nu_pdg", "nu_e", "true_nu_vtx_x", "true_nu_vtx_y", "true_nu_vtx_z", "nslice",
            "topological_score", "n_pfps", "reco_nu_vtx_sce_x", "reco_nu_vtx_sce_y", "reco_nu_vtx_sce_z"]
    nt = ak.concatenate([ak.from_parquet(s + ".ntuple.parquet", columns=cols) for s in a.ntuple])
    k_nt = key(ak.to_numpy(nt.run), ak.to_numpy(nt["sub"]), ak.to_numpy(nt.evt))
    if len(np.unique(k_nt)) != len(k_nt):
        print(f"warning: {len(k_nt) - len(np.unique(k_nt))} duplicate (run, subrun, event) in the NTuples")
    tr = ak.concatenate([ak.from_parquet(s + ".truth.parquet", columns=["event_index", "event_id", "nu_pdg", "nu_energy", "nu_vtx"]) for s in a.open])
    rc = [ak.from_parquet(s + ".reco.parquet", columns=["event_id", "slice_nu_score", "n_pfp", "slice_vtx"]) for s in a.open]
    rc = ak.concatenate(rc)
    eid = ak.to_numpy(tr.event_id).reshape(len(tr), -1)
    k_op = key(eid[:, 0], eid[:, 1], eid[:, 2])
    found = np.isin(k_op, k_nt)
    R = {"open_events": int(len(k_op)), "ntuple_events": int(len(k_nt)), "open_found_in_ntuple": float(found.mean())}
    print(f"open events {len(k_op):,}; NTuple events {len(k_nt):,}; open events found in the NTuples: {found.mean():.4f}")
    if found.any():
        pos = {int(k): i for i, k in enumerate(k_nt)}
        io = np.where(found)[0]; inn = np.array([pos[int(k)] for k in k_op[io]])
        g = lambda k: ak.to_numpy(nt[k])[inn]
        v_op = ak.to_numpy(tr.nu_vtx).reshape(len(tr), 3)[io]
        v_nt = np.stack([clean(g(f"true_nu_vtx_{c}")) for c in "xyz"], 1)
        R["truth_same_pdg"] = float(np.mean(ak.to_numpy(tr.nu_pdg)[io] == g("nu_pdg")))
        R["truth_energy_max_rel_diff"] = float(np.nanmax(np.abs(ak.to_numpy(tr.nu_energy)[io] / clean(g("nu_e")) - 1)))
        R["truth_vertex_max_diff_cm"] = float(np.nanmax(np.abs(v_op - v_nt)))
        # reconstruction, for the matched events
        rid = ak.to_numpy(rc.event_id).reshape(len(rc), -1); k_rc = key(rid[:, 0], rid[:, 1], rid[:, 2])
        sl_op = np.isin(k_op[io], k_rc); sl_nt = g("nslice") == 1
        R["reco_slice_agreement"] = float(np.mean(sl_op == sl_nt))
        both = sl_op & sl_nt
        if both.any():
            rpos = {int(k): i for i, k in enumerate(k_rc)}
            ir = np.array([rpos[int(k)] for k in k_op[io][both]])
            R["reco_score_max_abs_diff"] = float(np.nanmax(np.abs(ak.to_numpy(rc.slice_nu_score)[ir] - clean(g("topological_score")[both]))))
            R["reco_npfp_agreement"] = float(np.mean(ak.to_numpy(rc.n_pfp)[ir] == g("n_pfps")[both]))
            vr_op = ak.to_numpy(rc.slice_vtx).reshape(len(rc), 3)[ir]
            vr_nt = np.stack([clean(g(f"reco_nu_vtx_sce_{c}")[both]) for c in "xyz"], 1)
            R["reco_vertex_median_dist_cm"] = float(np.nanmedian(np.linalg.norm(vr_op - vr_nt, axis=1)))
        for k, v in R.items():
            if k not in ("open_events", "ntuple_events", "open_found_in_ntuple"):
                print(f"  {k}: {v:.4g}")
        print("same simulated events" if R["truth_same_pdg"] == 1 and R["truth_vertex_max_diff_cm"] < 0.01 else
              "TRUTH DIFFERS: same IDs, different events (stop here and find out why)")
        if "reco_score_max_abs_diff" in R:
            same_reco = R["reco_slice_agreement"] > 0.999 and R["reco_score_max_abs_diff"] < 1e-3 and R["reco_npfp_agreement"] > 0.999
            print("same reconstruction" if same_reco else "reconstruction differs (reprocessed?): see the numbers above")
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
