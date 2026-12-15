#!/usr/bin/env python
"""The PFParticle summary closure of a trained NTuple model, the like-for-like counterpart of XSuM-MINERvA's prong
closure (xsum/ntuple/closure.py says what goes in). New evaluations write it into metrics.json as closure_pfp_summary;
this script gets it for models trained before that, and adds the label-swap noise floor.

    python scripts/evaluate/pfp_summary_closure.py reports/nt_v3/pfp/model.pt --stems data/ntuple/run1 --split test --null 5

--all-slices also keeps events whose slice is cosmic on either side (pooled cosmic slices are copies of real ones, so
they dilute the test; the default keeps neutrino-matched slices on both sides).
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.ntuple.closure import SUMMARY_NAMES, closure_from_generated  # noqa: E402
from xsum.ntuple.dataset import NTupleDataset  # noqa: E402
from xsum.ntuple.generate import generate, real_events  # noqa: E402
from xsum.ntuple.train import apply_holdout, eval_loader, eval_rows, load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--stems", nargs="+", required=True)
ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=None, help="first n events of the split")
ap.add_argument("--null", type=int, default=0, help="label-swapped refits for the noise floor")
ap.add_argument("--no-rules", action="store_true", help="leave the generated PFParticle rows as the flow drew them");
ap.add_argument("--all-slices", action="store_true"); ap.add_argument("--out", default=None, help="write the result as JSON")
ap.add_argument("--device", default="cuda"); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

model, tf, ptf, c = load_model(a.model, device=a.device)
ds = NTupleDataset(a.stems, n_events=c.get("n_events")); apply_holdout(ds, c.get("holdout"))
idx = eval_rows(ds, a.split)[: a.n]
G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, 512, a.seed, c.get("tok_physics", False)), a.steps, a.device, a.seed,
             rules=not a.no_rules)
M = closure_from_generated(ds, idx, real_events(ds, idx), G, a.seed, a.null, matched_only=not a.all_slices)
print(f"{a.model}: {M['n_events']} events ({'all' if a.all_slices else 'neutrino-matched'} slices, {a.split} split, "
      f"rules {'off' if a.no_rules else 'on'})")
for k in ("summary_only", "truth_plus_summary", "truth_plus_vertex"):
    print(f"  {k:20s} {M.get(k, float('nan')):.3f}")
if "null_summary_only" in M:
    print(f"  noise floor          {M['null_summary_only']['mean']:.3f} +- {M['null_summary_only']['std']:.3f} ({a.null} label swaps)")
if "by_summary" in M:
    print("  single summaries: " + ", ".join(f"{k} {M['by_summary'][k]:.3f}" for k in sorted(SUMMARY_NAMES, key=lambda k: -M['by_summary'][k])))
print("  XSuM-MINERvA (prongs): summary only 0.518, truth + summary 0.512, truth + vertex z 0.511")
if a.out:
    pathlib.Path(a.out).write_text(json.dumps(M, indent=1))
