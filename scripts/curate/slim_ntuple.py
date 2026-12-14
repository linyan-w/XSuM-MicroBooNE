#!/usr/bin/env python
"""PeLEE NTuples (searchingfornues) -> Parquet. Every branch of nuselection/NeutrinoSelectionFilter, read in chunks so
memory stays calm, plus the SubRun tree (run, subRun, pot) so the exposure always travels with the events.

    python scripts/curate/slim_ntuple.py OUT_STEM file1.root [file2.root ...] [--step 100000]

writes OUT_STEM.ntuple.parquet (one row per event) and OUT_STEM.subrun.parquet, and prints the event count and the
summed POT. Branches that only some input files have are dropped (the files of one sample share a schema).
"""
import argparse
import pathlib
import time

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import uproot

EVENT_TREE = "nuselection/NeutrinoSelectionFilter"
SUBRUN_TREE = "nuselection/SubRun"
DROP = {"swtrig"}   # uninitialised memory in the trimmed Run 1 overlay NTuples, not 0/1: it doesn't make the trip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_stem"); ap.add_argument("inputs", nargs="+"); ap.add_argument("--step", type=int, default=100_000)
    a = ap.parse_args()
    out = pathlib.Path(a.out_stem); out.parent.mkdir(parents=True, exist_ok=True)
    common = None
    for f in a.inputs:
        names = set(uproot.open(f)[EVENT_TREE].keys())
        common = names if common is None else common & names
    branches = sorted(common - DROP)
    t0 = time.time(); n = 0; writer = None
    for f in a.inputs:
        tree = uproot.open(f)[EVENT_TREE]
        for chunk in tree.iterate(branches, step_size=a.step, library="ak"):
            table = ak.to_arrow_table(chunk, extensionarray=False)
            if writer is None:
                writer = pq.ParquetWriter(str(out) + ".ntuple.parquet", table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema)); n += len(chunk)
            print(f"  {pathlib.Path(f).name}: {n:,} events, {time.time() - t0:.0f} s", flush=True)
    writer.close()
    sub = [uproot.open(f)[SUBRUN_TREE].arrays(library="np") for f in a.inputs]
    cols = {k: np.concatenate([s[k] for s in sub]) for k in sub[0]}
    pq.write_table(pa.table(cols), str(out) + ".subrun.parquet")
    pot = float(np.sum(cols.get("pot", np.zeros(1))))
    print(f"{out}.ntuple.parquet: {n:,} events, {len(branches)} branches; {out}.subrun.parquet: "
          f"{len(cols['run']):,} subruns, POT {pot:.4e}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
