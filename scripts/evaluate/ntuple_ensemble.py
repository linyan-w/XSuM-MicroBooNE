#!/usr/bin/env python
"""The ensemble: independent trainings (different seeds) of the NTuple surrogate, evaluated on the same test events.
Their spread is the model uncertainty; full simulation inside the band is closure.

    python scripts/evaluate/ntuple_ensemble.py --members reports/nt_v2 reports/nt_v2_s1 reports/nt_v2_s2 reports/nt_v2_s3 \
        --out reports/ensemble

For every cut of the nu_mu CC selection and every bin of the selected muon momentum, angle and PFParticle
multiplicity: full simulation (with its statistical error), the ensemble mean and spread, and the pull
    (mean - full sim.) / sqrt(stat_full^2 + stat_surrogate^2 + spread^2),
which should scatter around 0 with width 1 if the band is honest. Writes ensemble.json and figures.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DISTS = {"mu_p": ("selected muon momentum (GeV/c)", np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0])),
         "mu_cos": ("selected muon cos(theta)", np.linspace(-1, 1, 21)),
         "n_prim": ("primary PFParticles, selected events", np.arange(0.5, 7.5, 1.0))}


def load(member, sub):
    d = pathlib.Path(member) / sub
    return json.loads((d / "metrics.json").read_text()), dict(np.load(d / "samples.npz"))


def pulls(real, rerr, members, merr):
    mean, spread = members.mean(0), members.std(0, ddof=1) if len(members) > 1 else np.zeros(members.shape[1])
    den = np.sqrt(rerr ** 2 + merr.mean(0) ** 2 + spread ** 2)
    return mean, spread, np.divide(mean - real, den, out=np.zeros_like(mean), where=den > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--eval-subdir", default="eval")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = [load(m, a.eval_subdir) for m in a.members]
    ids = runs[0][1]["event_id"]
    for m, (_, d) in zip(a.members, runs):
        if not np.array_equal(d["event_id"], ids):
            raise SystemExit(f"{m}: not the same test events as {a.members[0]} (different --n-events or split?)")
    R = {"members": a.members, "n_events": int(len(ids))}

    # the cut-flow
    cuts = [r["cut"] for r in runs[0][0]["cutflow"]["full_sim"]]
    fig, axs = plt.subplots(2, 1, figsize=(6.8, 6.4), sharex=True)
    x = np.arange(len(cuts)); R["cutflow"] = {}
    for ax, q in zip(axs, ("efficiency", "purity")):
        real = np.array([r[q] for r in runs[0][0]["cutflow"]["full_sim"]])
        rerr = np.array([r[q + "_err"] for r in runs[0][0]["cutflow"]["full_sim"]])
        mem = np.array([[r[q] for r in M["cutflow"]["surrogate"]] for M, _ in runs])
        merr = np.array([[r[q + "_err"] for r in M["cutflow"]["surrogate"]] for M, _ in runs])
        mean, spread, pull = pulls(real, rerr, mem, merr)
        R["cutflow"][q] = {"cuts": cuts, "full_sim": real.tolist(), "full_sim_err": rerr.tolist(), "members": mem.tolist(),
                           "mean": mean.tolist(), "spread": spread.tolist(), "pull": pull.tolist()}
        ax.fill_between(x, (mean - spread) / real, (mean + spread) / real, color="C1", alpha=0.3, label="ensemble mean +- spread")
        for row in mem:
            ax.plot(x, row / real, color="C1", lw=0.6, alpha=0.6)
        ax.errorbar(x, np.ones_like(real), rerr / real, fmt="o", color="k", ms=3, capsize=2, label="full sim. (stat.)")
        ax.set_ylabel(f"{q}: surrogate / full sim."); ax.axhline(1, color="0.6", lw=0.8)
        for i, p in enumerate(pull):
            ax.annotate(f"{p:+.1f}", (i, (mean[i] + spread[i]) / real[i]), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=7, color="C1")
    axs[0].legend(frameon=False, fontsize=8); axs[0].set_title(f"nu_mu CC cut-flow, {len(runs)} members (pulls annotated)", fontsize=10)
    axs[1].set_xticks(x); axs[1].set_xticklabels(cuts, rotation=25, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "ensemble_cutflow.png", dpi=140); plt.close(fig)

    # selected-event distributions (final cut)
    fig, axs = plt.subplots(2, len(DISTS), figsize=(5 * len(DISTS), 6.4), sharex="col", gridspec_kw={"height_ratios": [2.2, 1]})
    R["distributions"] = {}
    d0 = runs[0][1]
    for j, (var, (xl, edges)) in enumerate(DISTS.items()):
        rsel = d0["real_passed"][:, -1]
        real = np.histogram(d0[f"real_{var}"][rsel], edges)[0].astype(float); rerr = np.sqrt(real)
        mem = np.array([np.histogram(d[f"sur_{var}"][d["sur_passed"][:, -1]], edges)[0] for _, d in runs], float)
        mean, spread, pull = pulls(real, rerr, mem, np.sqrt(mem))
        ok = real > 0
        chi2 = float(np.sum(pull[ok] ** 2)); ndf = int(ok.sum())
        R["distributions"][var] = {"edges": edges.tolist(), "full_sim": real.tolist(), "mean": mean.tolist(),
                                   "spread": spread.tolist(), "pull": pull.tolist(), "chi2": chi2, "ndf": ndf}
        c = 0.5 * (edges[1:] + edges[:-1]); w = np.diff(edges)
        axs[0, j].bar(c, 2 * spread, w, mean - spread, color="C1", alpha=0.3, label="ensemble mean +- spread")
        axs[0, j].step(edges, np.r_[mean, mean[-1]], where="post", color="C1", lw=1)
        axs[0, j].errorbar(c, real, rerr, fmt="o", color="k", ms=3, capsize=2, label="full sim.")
        axs[0, j].set_title(f"{xl}: chi2/ndf {chi2:.1f}/{ndf}", fontsize=9)
        axs[1, j].bar(c, pull, w * 0.8, color="C1"); axs[1, j].axhline(0, color="0.6", lw=0.8)
        for yv in (-2, 2):
            axs[1, j].axhline(yv, color="0.8", lw=0.6, ls="--")
        axs[1, j].set_ylabel("pull"); axs[1, j].set_xlabel(xl)
        if var == "mu_p":
            axs[0, j].set_xscale("log")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "ensemble_distributions.png", dpi=140); plt.close(fig)

    allp = np.concatenate([R["cutflow"][q]["pull"] for q in ("efficiency", "purity")]
                          + [v["pull"] for v in R["distributions"].values()])
    R["pull_summary"] = {"mean": float(allp.mean()), "std": float(allp.std()), "max_abs": float(np.abs(allp).max()), "n": int(len(allp))}
    (out / "ensemble.json").write_text(json.dumps(R, indent=1, default=float))
    print(f"{len(runs)} members, {len(ids)} test events")
    for q in ("efficiency", "purity"):
        C = R["cutflow"][q]
        print(f"  {q:10s} " + "  ".join(f"{c[:12]:>12s} {f:.3f}|{m:.3f}+-{s:.3f} ({p:+.1f})" for c, f, m, s, p in
                                       zip(C["cuts"], C["full_sim"], C["mean"], C["spread"], C["pull"])))
    for var, v in R["distributions"].items():
        print(f"  {var:8s} chi2/ndf {v['chi2']:.1f}/{v['ndf']}")
    ps = R["pull_summary"]
    print(f"  all pulls: mean {ps['mean']:+.2f}, std {ps['std']:.2f}, max |pull| {ps['max_abs']:.1f} over {ps['n']}")
    print(f"figures: {out}/ensemble_cutflow.png, ensemble_distributions.png")


if __name__ == "__main__":
    main()
