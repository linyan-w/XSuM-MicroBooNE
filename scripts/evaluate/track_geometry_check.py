#!/usr/bin/env python
"""Where the surrogate puts its tracks, next to the full simulation: the share of very short tracks, of vertices and
track starts outside the active volume, and how far track starts sit from the vertex. The wall coordinates
(xsum.ntuple.geometry) turn a start point misplaced on the edge of the detector into a collapsed track, so these are
the numbers to watch when the track lengths look wrong.

    python scripts/evaluate/track_geometry_check.py reports/nt_v4/pfp/model.pt --stems data/ntuple/run1 --split test
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.ntuple import geometry as g  # noqa: E402
from xsum.ntuple.dataset import NT_PFP_FIELDS as F  # noqa: E402
from xsum.ntuple.dataset import NTupleDataset  # noqa: E402
from xsum.ntuple.generate import generate  # noqa: E402
from xsum.ntuple.train import eval_loader, eval_rows, load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--stems", nargs="+", required=True)
ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=50000, help="events to generate")
ap.add_argument("--device", default="cuda"); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

model, tf, ptf, c = load_model(a.model, device=a.device)
ds = NTupleDataset(a.stems)
idx = eval_rows(ds, a.split)[: a.n]
G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, 512, a.seed, c.get("tok_physics", False)), a.steps,
             a.device, a.seed, pool=True)
inside = lambda v: np.all((v >= g.BOX_LO) & (v <= g.BOX_HI), -1)
print(f"{len(idx)} {a.split} events; matched (neutrino) slices only, cosmic slices come from the pool\n")
for name, vtx, P, pm, matched in (("full sim", ds.reco_vtx[idx], ds.pfp[idx], ds.pfp_mask[idx], ds.matched[idx]),
                                  ("surrogate", G["vtx"], G["P"][:, : ds.pfp.shape[1]], G["pmask"][:, : ds.pfp.shape[1]], G["matched"])):
    m = pm & matched[:, None]
    V = np.broadcast_to(vtx[:, None, :], m.shape + (3,))[m]; Q = P[m]
    L = Q[:, F.index("trk_len")]; ok = np.isfinite(L)
    s = V + Q[:, g.START]; d = np.linalg.norm(Q[:, g.START], axis=1)
    print(f"{name:10s} slices {matched.sum():7d}  vertex outside {np.mean(~inside(vtx[matched])):.3f} | tracks {ok.sum():7d}"
          f"  L<1.2 cm {np.mean(L[ok] < 1.2):.3f}  L<2 cm {np.mean(L[ok] < 2):.3f}  start outside {np.mean(~inside(s[ok])):.3f}"
          f"  |start - vertex| median {np.median(d[ok]):.1f} cm, 90% {np.quantile(d[ok], .9):.1f} cm")
