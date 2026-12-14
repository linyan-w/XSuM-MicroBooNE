#!/usr/bin/env python
"""Run the NTuple surrogate on a set of NTuple events and write the result in the PeLEE NTuple format, next to the
real events (the "twin"): the same events, once through full simulation and once through the surrogate, so any
selection can be run on both and compared.

    python scripts/infer/surrogate_to_pelee.py reports/nt_v2/pfp/model.pt out/twin --stems data/ntuple/run1 --split test --real

writes, for each of surrogate (and real, with --real):
  out/twin.surrogate.parquet         every branch of nuselection/NeutrinoSelectionFilter, one row per event
  out/twin.surrogate.counted.root    the same as a ROOT TTree with counted arrays, plus nuselection/SubRun (the POT)
Then, in an environment with ROOT, turn the counted arrays into std::vector branches, the layout xsec_analyzer reads:
  root -l -b -q 'scripts/infer/pelee_vectors.C("out/twin.surrogate.counted.root", "out/twin.surrogate.root")'
The split is by subrun, so the subruns of the chosen events are complete and the SubRun tree's POT is exact for them.
Which branches are generated, copied or defaulted: xsum/ntuple/pelee.py.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import awkward as ak  # noqa: E402
import numpy as np  # noqa: E402

from xsum.ntuple.dataset import NTupleDataset  # noqa: E402
from xsum.ntuple.generate import generate  # noqa: E402
from xsum.ntuple.pelee import surrogate_records, write_counted_root  # noqa: E402
from xsum.ntuple.train import apply_holdout, eval_loader, eval_rows, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model"); ap.add_argument("out_stem"); ap.add_argument("--stems", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val", "all"]); ap.add_argument("--real", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=64); ap.add_argument("--no-pool", action="store_true")
    ap.add_argument("--n-events", type=int, default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out_stem); out.parent.mkdir(parents=True, exist_ok=True)
    model, tf, ptf, c = load_model(a.model, a.device)
    n_ev = a.n_events if a.n_events is not None else c.get("n_events")
    ds = NTupleDataset(a.stems, n_events=n_ev); apply_holdout(ds, c.get("holdout"))
    idx = eval_rows(ds, a.split)
    raw = ak.concatenate([ak.from_parquet(s + ".ntuple.parquet")[:n_ev] if n_ev else ak.from_parquet(s + ".ntuple.parquet") for s in a.stems])
    if len(raw) != len(ds):
        raise SystemExit(f"the Parquet ({len(raw)}) and the dataset ({len(ds)}) disagree on the number of events")
    print(f"{len(idx):,} {a.split} events; sampling the surrogate", flush=True)
    G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, a.bs, a.seed, c.get("tok_physics", False)), a.steps, a.device, a.seed, not a.no_pool)
    ref = raw[idx]; pick = np.where(G["pick"] >= 0, G["pick"], 0)
    sur = surrogate_records(G, ref, raw[pick])
    sub = ak.concatenate([ak.from_parquet(s + ".subrun.parquet") for s in a.stems])
    keys = set(zip(ds.event_id[idx, 0].tolist(), ds.event_id[idx, 1].tolist()))
    keep = np.array([(int(r), int(s)) in keys for r, s in zip(ak.to_numpy(sub.run), ak.to_numpy(sub.subRun))])
    subrun = {k: ak.to_numpy(sub[k])[keep] for k in sub.fields}
    pot = float(subrun["pot"].sum()) if "pot" in subrun else float("nan")
    todo = [("surrogate", sur)] + ([("real", ref)] if a.real else [])
    for name, ev in todo:
        ak.to_parquet(ev, f"{out}.{name}.parquet")
        write_counted_root(f"{out}.{name}.counted.root", ev, subrun)
        print(f"{out}.{name}.parquet / .counted.root: {len(ev):,} events, {len(ev.fields)} branches", flush=True)
    print(f"{len(subrun.get('run', [])):,} subruns, POT {pot:.4e} (complete subruns: the split is by subrun)")
    print(f"pooled cosmic slices: {int((G['pick'] >= 0).sum()):,}; next, with ROOT:")
    for name, _ in todo:
        print(f"  root -l -b -q 'scripts/infer/pelee_vectors.C(\"{out}.{name}.counted.root\", \"{out}.{name}.root\")'")


if __name__ == "__main__":
    main()
