#!/usr/bin/env python
"""How much of each logit column sits at, or right next to, the edges of [0, 1]? Answers whether a clip is enough or
whether the edge needs its own flag (a pile-up at exactly 0 or 1, like the PFParticle score's score_is0/score_is1).

    python scripts/evaluate/edge_fraction.py --stems data/slim/BNB_All_NoWire_00

Training split only, each column on the events where it exists (nu score: a slice; flash time: a beam flash).
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.constants import BEAM_WINDOW_US  # noqa: E402
from xsum.data.dataset import EventDataset  # noqa: E402

EPS_LIST = (1e-2, 1e-3, 1e-4, 1e-6)


def report(name, p):
    p = p[np.isfinite(p)]
    print(f"{name}: {len(p):,} values")
    print(f"  exactly 0: {np.mean(p <= 0):.4f}   exactly 1: {np.mean(p >= 1):.4f}")
    for e in EPS_LIST:
        lo, hi = np.mean(p < e), np.mean(p > 1 - e)
        edge = np.log((1 - e) / e)
        print(f"  eps {e:.0e}: below {lo:.4f}, above {hi:.4f}  (clipped values land at +-{edge:.1f} before scaling)")
    q = np.clip(p, 1e-6, 1 - 1e-6); u = np.log(q / (1 - q))
    print(f"  logit p1 / p16 / p50 / p84 / p99: " + " / ".join(f"{v:.2f}" for v in np.percentile(u, [1, 16, 50, 84, 99])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", nargs="+", required=True)
    a = ap.parse_args()
    ds = EventDataset(a.stems)
    tr = ds.split == 0
    report("nu score", ds.event[tr & ds.has_slice, 3].astype(np.float64))
    lo, hi = BEAM_WINDOW_US
    report(f"flash time, rescaled onto the {lo}-{hi} us window", (ds.event[tr & ds.flash_found, 8].astype(np.float64) - lo) / (hi - lo))


if __name__ == "__main__":
    main()
