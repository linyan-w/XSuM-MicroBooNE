#!/usr/bin/env python
"""What the backtracked_* branches say about how true particles become PFParticles, before anything is built on them.

For every PFParticle in a neutrino-matched slice, the NTuple records the true particle that contributed most of its hits
(backtracked_pdg, momentum, start, purity, completeness; pdg 0 = nothing). This script maps each one onto the truth
tokens the model sees (same particle type, momentum within --tol) and reports:

  unmatched     PFParticles with no backtracked particle (cosmic or noise hits)
  token         matched to exactly one truth token / ambiguous (several tokens fit)
  secondary     backtracked to a particle that is not a truth token (a descendant, or below the token threshold)
  per token     how many PFParticles each truth token produced: 0 (missed), 1, 2+ (fragmented), by particle type
  merging       purity of the backtracked match (below 1: hits from more than one particle)

It reads the NTuples only, so it runs anywhere (GPVM, CPU):

    python scripts/evaluate/backtrack_stats.py --stems data/ntuple/run1 --split test
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.constants import CLASS_NAMES, PDG_CLASS  # noqa: E402
from xsum.ntuple.dataset import NT_PFP_TRUTH as TR  # noqa: E402
from xsum.ntuple.dataset import NTupleDataset  # noqa: E402
from xsum.ntuple.train import eval_rows  # noqa: E402

MASS = {1: .1056584, 2: .1056584, 3: .000511, 4: .000511, 5: 0.0, 6: .9382721, 7: .9395654, 8: .1395704, 9: .1395704,
        10: .1349768, 11: .493677, 12: .497611, 13: 1.115683, 14: 0.0}

ap = argparse.ArgumentParser()
ap.add_argument("--stems", nargs="+", required=True); ap.add_argument("--split", default="test")
ap.add_argument("--n", type=int, default=None); ap.add_argument("--tol", type=float, default=0.02, help="relative momentum tolerance")
a = ap.parse_args()

ds = NTupleDataset(a.stems)
ev = eval_rows(ds, a.split)[: a.n]
ev = ev[ds.has_slice[ev] & ds.matched[ev]]
pm, Tr = ds.pfp_mask[ev], ds.pfp_truth[ev]
cls, feat, tm = ds.cls[ev], ds.feat[ev], ds.mask[ev]
m = np.vectorize(lambda k: MASS.get(int(k), 0.0))(cls)
pmag = np.sqrt(np.maximum(feat[..., 0] ** 2 + 2 * feat[..., 0] * m, 0))
tok_p = pmag[..., None] * feat[..., 1:4]                                     # [n, t, 3] token momentum
bt_cls = np.vectorize(lambda k: PDG_CLASS.get(int(k), 0) if np.isfinite(k) and k != 0 else 0)(Tr[..., 0])
bt_p = Tr[..., [TR.index("px"), TR.index("py"), TR.index("pz")]]

n_pfp = int(pm.sum()); unmatched = pm & (bt_cls == 0)
d = np.linalg.norm(bt_p[:, :, None, :] - tok_p[:, None, :, :], axis=-1)    # [n, w, t]
ok = (bt_cls[:, :, None] == cls[:, None, :]) & tm[:, None, :] & (d <= a.tol * np.maximum(pmag[:, None, :], 0.01))
nfit = ok.sum(-1)
one, amb, sec = pm & ~unmatched & (nfit == 1), pm & ~unmatched & (nfit > 1), pm & ~unmatched & (nfit == 0)
print(f"{len(ev)} neutrino-matched slices ({a.split} split), {n_pfp} PFParticles, {int(tm.sum())} truth tokens\n")
print(f"PFParticles:  unmatched {unmatched.sum() / n_pfp:.3f}  |  one token {one.sum() / n_pfp:.3f}  ambiguous {amb.sum() / n_pfp:.3f}"
      f"  secondary / not a token {sec.sum() / n_pfp:.3f}")
pur = Tr[..., TR.index("purity")]; com = Tr[..., TR.index("completeness")]
mm = pm & ~unmatched
print(f"merging:      purity < 0.9 for {np.mean(pur[mm] < 0.9):.3f} of matched PFParticles (median purity {np.nanmedian(pur[mm]):.3f}, "
      f"completeness {np.nanmedian(com[mm]):.3f})")
sec_types = bt_cls[sec]
if sec.any():
    u, c = np.unique(sec_types, return_counts=True)
    print("secondary types: " + ", ".join(f"{CLASS_NAMES[k]} {v / sec.sum():.2f}" for k, v in sorted(zip(u, c), key=lambda x: -x[1])[:6]))

# per token: how many PFParticles point at it (counting an ambiguous PFParticle towards its nearest token)
near = np.where(ok, d, np.inf).argmin(-1)
cnt = np.zeros(tm.shape, int)
for i, w in zip(*np.where(one | amb)):
    cnt[i, near[i, w]] += 1
print(f"\n{'truth token':10s} {'n':>7s} {'missed':>7s} {'one':>6s} {'2+':>6s}")
for k in (1, 6, 8, 9, 5, 3, 10, 7):
    s = tm & (cls == k)
    if s.sum():
        c = cnt[s]; print(f"{CLASS_NAMES[k]:10s} {s.sum():7d} {np.mean(c == 0):7.3f} {np.mean(c == 1):6.3f} {np.mean(c >= 2):6.3f}")
s = tm & (cls > 0); c = cnt[s]
print(f"{'all':10s} {s.sum():7d} {np.mean(c == 0):7.3f} {np.mean(c == 1):6.3f} {np.mean(c >= 2):6.3f}")
