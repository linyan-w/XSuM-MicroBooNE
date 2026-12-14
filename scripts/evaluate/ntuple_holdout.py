#!/usr/bin/env python
"""The generalisation test: a surrogate trained without one interaction channel (GENIE code 10 = MEC), against the
full surrogate and full simulation, on the test events of that channel only. If the holdout model reproduces them about
as well as the model that saw the channel in training, the surrogate has learnt the detector rather than the generator,
which is what running it on another generator relies on. XSuM-MINERvA did the same with 2p2h.

    # both evaluated on MEC test events (EVAL_INT=10 in scripts/nersc/train_ntuple.sh writes eval_int10/)
    python scripts/evaluate/ntuple_holdout.py --full reports/nt_v2 --holdout reports/nt_hold_mec --sub eval_int10 \
        --out reports/holdout_mec
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DISTS = {"mu_p": ("selected muon momentum (GeV/c)", np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 3.0])),
         "mu_cos": ("selected muon cos(theta)", np.linspace(-1, 1, 11)),
         "n_prim": ("primary PFParticles, selected events", np.arange(0.5, 6.5, 1.0))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", required=True); ap.add_argument("--holdout", required=True)
    ap.add_argument("--sub", default="eval_int10"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    load = lambda d: (json.loads((pathlib.Path(d) / a.sub / "metrics.json").read_text()), dict(np.load(pathlib.Path(d) / a.sub / "samples.npz")))
    (Mf, df), (Mh, dh) = load(a.full), load(a.holdout)
    if not np.array_equal(df["event_id"], dh["event_id"]):
        raise SystemExit("the two evaluations are not on the same events")
    if not Mh.get("holdout"):
        print(f"warning: {a.holdout} was not trained with a holdout (config holdout = {Mh.get('holdout')})")
    R = {"full": a.full, "holdout": a.holdout, "holdout_codes": Mh.get("holdout"), "events": int(len(df["event_id"]))}
    cf = {k: Mf["cutflow"][k] for k in ("full_sim", "surrogate")}; cf["holdout"] = Mh["cutflow"]["surrogate"]
    R["cutflow"] = {k: [{"cut": r["cut"], "efficiency": r["efficiency"], "purity": r["purity"],
                         "efficiency_err": r["efficiency_err"], "purity_err": r["purity_err"]} for r in v] for k, v in cf.items()}
    fig, axs = plt.subplots(1, 1 + len(DISTS), figsize=(5 * (1 + len(DISTS)), 4.4))
    cuts = [r["cut"] for r in cf["full_sim"]]; x = np.arange(len(cuts))
    for key, (lab, col, mk) in {"full_sim": ("full sim.", "k", "o"), "surrogate": ("surrogate, trained with MEC", "C0", "s"),
                                "holdout": ("surrogate, never saw MEC", "C1", "^")}.items():
        e = np.array([r["efficiency"] for r in cf[key]]); er = np.array([r["efficiency_err"] for r in cf[key]])
        axs[0].errorbar(x + {"full_sim": 0, "surrogate": -0.1, "holdout": 0.1}[key], e, er, fmt=mk, color=col, ms=4, capsize=2,
                        label=lab, mfc="none" if key != "full_sim" else col)
    axs[0].set_xticks(x); axs[0].set_xticklabels(cuts, rotation=25, ha="right", fontsize=8)
    axs[0].set_ylabel("efficiency (MEC signal events)"); axs[0].legend(frameon=False, fontsize=8); axs[0].set_ylim(0, 1)
    R["distributions"] = {}
    for ax, (var, (xl, edges)) in zip(axs[1:], DISTS.items()):
        real = np.histogram(df[f"real_{var}"][df["real_passed"][:, -1]], edges)[0].astype(float)
        c = 0.5 * (edges[1:] + edges[:-1]); R["distributions"][var] = {"edges": edges.tolist(), "full_sim": real.tolist()}
        ax.errorbar(c, real, np.sqrt(real), fmt="o", color="k", ms=3, capsize=2, label="full sim.")
        for key, d, col in (("surrogate", df, "C0"), ("holdout", dh, "C1")):
            h = np.histogram(d[f"sur_{var}"][d["sur_passed"][:, -1]], edges)[0].astype(float)
            den = real + h; ok = den > 0
            chi2 = float(np.sum((h[ok] - real[ok]) ** 2 / den[ok]))
            R["distributions"][var][key] = {"counts": h.tolist(), "chi2": chi2, "ndf": int(ok.sum())}
            ax.step(edges, np.r_[h, h[-1]], where="post", color=col, label=f"{key}: chi2/ndf {chi2:.1f}/{int(ok.sum())}")
        ax.set_xlabel(xl); ax.legend(frameon=False, fontsize=7)
        if var == "mu_p":
            ax.set_xscale("log")
    fig.suptitle(f"MEC test events ({R['events']}): the holdout model never saw a MEC event", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "holdout.png", dpi=140); plt.close(fig)
    (out / "holdout.json").write_text(json.dumps(R, indent=1, default=float))
    print(f"MEC test events: {R['events']}")
    for i, c in enumerate(cuts):
        print(f"  {c:20s} efficiency: full sim {cf['full_sim'][i]['efficiency']:.3f}, with MEC {cf['surrogate'][i]['efficiency']:.3f}, "
              f"without MEC {cf['holdout'][i]['efficiency']:.3f}")
    for var, v in R["distributions"].items():
        print(f"  {var:8s} chi2/ndf  with MEC {v['surrogate']['chi2']:.1f}/{v['surrogate']['ndf']}   "
              f"without MEC {v['holdout']['chi2']:.1f}/{v['holdout']['ndf']}")
    print(f"figure: {out}/holdout.png")


if __name__ == "__main__":
    main()
