#!/usr/bin/env python
"""How much of the per-row PFParticle closure comes from rules between columns that the surrogate breaks?

In the NTuples some PFParticle columns follow exactly from others: nhits is the sum of the three planes, trk_dir is a unit
vector, and pfpdg_track is (almost always) trk_score > 0.5. The PFParticle flow draws all of them, so a generated row can
break a rule that no real row breaks, and the classifier behind classifier_auc_pfp can tell surrogate rows by that alone.

This script generates one set of surrogate events, then recomputes the per-row PFParticle closure (the same recipe as
evaluate()) with each rule forced onto the generated rows after the fact, and with all of them. If forcing the rules
brings the AUC well down, they are worth building into the model (derive the dependent columns instead of drawing
them), as the range momentum already is.

    python scripts/evaluate/pfp_consistency_check.py reports/nt_v3/pfp/model.pt --stems data/ntuple/run1 --split test
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.ntuple.dataset import NT_PFP_FIELDS as F  # noqa: E402
from xsum.ntuple.dataset import NTupleDataset  # noqa: E402
from xsum.ntuple.generate import generate, real_events  # noqa: E402
from xsum.ntuple.train import _auc, apply_holdout, eval_loader, eval_rows, load_model  # noqa: E402

I = {f: F.index(f) for f in F}
DIR = [I["trk_dir_x"], I["trk_dir_y"], I["trk_dir_z"]]


def rule_nhits(P):
    P = P.copy(); s = P[:, I["nhits_u"]] + P[:, I["nhits_v"]] + P[:, I["nhits_y"]]
    P[:, I["nhits"]] = np.where(np.isfinite(s), s, P[:, I["nhits"]]); return P


def rule_dir(P):
    P = P.copy(); d = P[:, DIR]; n = np.linalg.norm(d, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P[:, DIR] = np.where(n > 0, d / n, d)
    return P


def rule_pdg(P):
    P = P.copy(); s = P[:, I["trk_score"]]
    P[:, I["pfpdg_track"]] = np.where(np.isfinite(s), (s > 0.5).astype(float), P[:, I["pfpdg_track"]]); return P


RULES = {"nhits = u + v + y": rule_nhits, "|trk_dir| = 1": rule_dir, "pfpdg_track = (trk_score > 0.5)": rule_pdg}


def broken(P):
    """Fraction of rows breaking each rule (where the columns exist)."""
    out = {}
    with np.errstate(invalid="ignore"):
        s = P[:, I["nhits_u"]] + P[:, I["nhits_v"]] + P[:, I["nhits_y"]]; ok = np.isfinite(s) & np.isfinite(P[:, I["nhits"]])
        out["nhits = u + v + y"] = float(np.mean(np.abs(P[ok, I["nhits"]] - s[ok]) > 0.5))
        n = np.linalg.norm(P[:, DIR], axis=1); ok = np.isfinite(n)
        out["|trk_dir| = 1"] = float(np.mean(np.abs(n[ok] - 1) > 1e-3))
        sc, pg = P[:, I["trk_score"]], P[:, I["pfpdg_track"]]; ok = np.isfinite(sc) & np.isfinite(pg)
        out["pfpdg_track = (trk_score > 0.5)"] = float(np.mean((sc[ok] > 0.5) != (pg[ok] > 0.5)))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--stems", nargs="+", required=True)
ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=None, help="first n events of the split")
ap.add_argument("--device", default="cuda"); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

model, tf, ptf, c = load_model(a.model, device=a.device)
ds = NTupleDataset(a.stems, n_events=c.get("n_events")); apply_holdout(ds, c.get("holdout"))
idx = eval_rows(ds, a.split)[: a.n]
G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, 512, a.seed, c.get("tok_physics", False)), a.steps, a.device, a.seed)
R = real_events(ds, idx)
pr, pf = R["P"][R["pmask"]], G["P"][G["pmask"]]
vr = np.broadcast_to(R["vtx"][:, None, :], R["pmask"].shape + (3,))[R["pmask"]]
vf = np.broadcast_to(G["vtx"][:, None, :], G["pmask"].shape + (3,))[G["pmask"]]
geo = getattr(ptf, "geometry", None) is not None


def auc(Pf):
    xr = ptf.forward(pr, np.random.default_rng(a.seed), vr) if geo else ptf.forward(pr, np.random.default_rng(a.seed))
    xf = ptf.forward(Pf, np.random.default_rng(a.seed + 1), vf) if geo else ptf.forward(Pf, np.random.default_rng(a.seed + 1))
    return _auc(xr[:, ptf.cont_cols], xf[:, ptf.cont_cols], a.seed)


print(f"{a.model}: {len(pr)} full-sim and {len(pf)} surrogate PFParticles ({a.split} split)\n")
br, bf = broken(pr), broken(pf)
print(f"{'rule':34s} {'broken: full sim':>17s} {'surrogate':>10s}")
for k in RULES:
    print(f"{k:34s} {br[k]:17.3f} {bf[k]:10.3f}")
base = auc(pf)
print(f"\nper-row PFParticle closure: as generated {base:.3f}")
for k, f in RULES.items():
    print(f"  with '{k}' forced: {auc(f(pf)):.3f}")
Pall = pf
for f in RULES.values():
    Pall = f(Pall)
print(f"  with all three forced:   {auc(Pall):.3f}")
