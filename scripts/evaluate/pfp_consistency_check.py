#!/usr/bin/env python
"""How much of the per-row PFParticle closure comes from rules between columns that the surrogate breaks?

In the NTuples some PFParticle columns follow exactly from others (xsum/ntuple/rules.py lists them: the hit sum, the unit
direction, the track flag, the PID score as a function of the per-plane log-likelihoods). The PFParticle flow draws all of
them, so a generated row can break a rule that no real row breaks, and the classifier behind classifier_auc_pfp can tell
surrogate rows by that alone. Generation now applies the rules by default; this script switches that off to measure them.

This script generates one set of surrogate events, then recomputes the per-row PFParticle closure (the same recipe as
evaluate()) with each rule forced onto the generated rows after the fact, and with all of them, both ways round for the
PID score.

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
from xsum.ntuple.rules import RULE_NAMES, broken, enforce_pfp_rules  # noqa: E402
from xsum.ntuple.train import _auc, apply_holdout, eval_loader, eval_rows, load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--stems", nargs="+", required=True)
ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=None, help="first n events of the split")
ap.add_argument("--device", default="cuda"); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

model, tf, ptf, c = load_model(a.model, device=a.device)
ds = NTupleDataset(a.stems, n_events=c.get("n_events")); apply_holdout(ds, c.get("holdout"))
idx = eval_rows(ds, a.split)[: a.n]
G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, 512, a.seed, c.get("tok_physics", False)), a.steps, a.device, a.seed,
             rules=False)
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
for k in RULE_NAMES:
    print(f"{k:34s} {br[k]:17.3f} {bf[k]:10.3f}")
print(f"\nper-row PFParticle closure: as generated {auc(pf):.3f}")
for k in RULE_NAMES:
    print(f"  with '{k}' forced: {auc(enforce_pfp_rules(pf, only=[k])):.3f}")
print(f"  with all forced (PID score from the planes): {auc(enforce_pfp_rules(pf, 'planes')):.3f}")
print(f"  with all forced (PID score kept, planes shifted): {auc(enforce_pfp_rules(pf, 'score')):.3f}")
print(f"  with all forced (PID score from the planes):      {auc(enforce_pfp_rules(pf, 'planes')):.3f}")
