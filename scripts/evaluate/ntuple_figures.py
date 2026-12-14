#!/usr/bin/env python
"""Response figures of one NTuple evaluation (its samples.npz): how the selected muon's momentum and angle respond to
the truth, how the selection efficiency depends on the true muon momentum, and how the PFParticle multiplicity follows
the number of visible charged particles. Full simulation in black, surrogate in orange, the same test events for both.

    python scripts/evaluate/ntuple_figures.py reports/nt_v2/eval            # writes reports/nt_v2/eval/figures/response_*.png

Momentum is by range for a muon that stops inside the containment volume and by multiple scattering otherwise, as in
the CC1muNp0pi selection; the two are shown separately because their resolutions differ by an order of magnitude.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

P_EDGES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0])
COS_EDGES = np.linspace(-1, 1, 11)


def binned_quantiles(x, y, edges):
    """Median and 16/84% of y in bins of x (NaN for bins with fewer than 10 entries)."""
    out = np.full((len(edges) - 1, 3), np.nan)
    b = np.digitize(x, edges) - 1
    for i in range(len(edges) - 1):
        v = y[(b == i) & np.isfinite(y)]
        if len(v) >= 10:
            out[i] = np.percentile(v, [16, 50, 84])
    return out


def efficiency(x, passed, edges):
    n = np.histogram(x, edges)[0].astype(float); k = np.histogram(x[passed], edges)[0].astype(float)
    e = np.divide(k, n, out=np.full_like(n, np.nan), where=n > 0)
    return e, np.sqrt(np.clip(e * (1 - e), 0, None) / np.maximum(n, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    a = ap.parse_args()
    d = dict(np.load(pathlib.Path(a.eval_dir) / "samples.npz")); fig_dir = pathlib.Path(a.eval_dir) / "figures"
    fig_dir.mkdir(exist_ok=True)
    sig = d["signal"] & np.isfinite(d["true_mu_p"]); tp, tc = d["true_mu_p"], d["true_mu_cos"]
    sides = {"real": ("full sim.", "k"), "sur": ("surrogate", "C1")}
    summary = {}

    # momentum and angle response of the selected signal muon, contained (range) and exiting (MCS) separately
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    mid = 0.5 * (P_EDGES[1:] + P_EDGES[:-1]); cmid = 0.5 * (COS_EDGES[1:] + COS_EDGES[:-1])
    for s, (lab, col) in sides.items():
        sel = sig & d[f"{s}_passed"][:, -1]
        for ax, cont, name in ((axs[0], True, "contained (range)"), (axs[1], False, "exiting (MCS)")):
            m = sel & (d[f"{s}_mu_contained"] == cont)
            q = binned_quantiles(tp[m], d[f"{s}_mu_p"][m] / tp[m], P_EDGES)
            ax.plot(mid, q[:, 1], "-o", color=col, ms=3, label=lab)
            ax.fill_between(mid, q[:, 0], q[:, 2], color=col, alpha=0.15)
            ax.set_title(f"muon momentum, {name}", fontsize=10)
            summary[f"{s}_p_response_{'contained' if cont else 'exiting'}"] = q.tolist()
        q = binned_quantiles(tc[sel], d[f"{s}_mu_cos"][sel] - tc[sel], COS_EDGES)
        axs[2].plot(cmid, q[:, 1], "-o", color=col, ms=3, label=lab); axs[2].fill_between(cmid, q[:, 0], q[:, 2], color=col, alpha=0.15)
        summary[f"{s}_cos_response"] = q.tolist()
    for ax in axs[:2]:
        ax.set_xscale("log"); ax.set_xlabel("true muon momentum (GeV/c)"); ax.set_ylabel("reco / true (median, 16-84%)")
        ax.axhline(1, color="0.6", lw=0.8)
    axs[2].set_xlabel("true cos(theta)"); axs[2].set_ylabel("reco - true (median, 16-84%)"); axs[2].axhline(0, color="0.6", lw=0.8)
    axs[2].set_title("muon angle", fontsize=10); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "response_muon.png", dpi=140); plt.close(fig)

    # selection efficiency against the true muon momentum and angle
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for s, (lab, col) in sides.items():
        for ax, x, edges, xl in ((axs[0], tp, P_EDGES, "true muon momentum (GeV/c)"), (axs[1], tc, COS_EDGES, "true cos(theta)")):
            e, err = efficiency(x[sig], d[f"{s}_passed"][sig, -1], edges); c = 0.5 * (edges[1:] + edges[:-1])
            ax.errorbar(c, e, err, fmt="o" if s == "real" else "s", color=col, ms=3, capsize=2, label=lab, mfc="none" if s == "sur" else col)
            ax.set_xlabel(xl); ax.set_ylabel("efficiency after the muon-candidate cut"); ax.set_ylim(0, 1)
            summary[f"{s}_eff_vs_{'p' if x is tp else 'cos'}"] = e.tolist()
    axs[0].set_xscale("log"); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "efficiency_vs_truth.png", dpi=140); plt.close(fig)

    # PFParticle multiplicity against visible charged particles (events with a slice), row-normalised
    K = 6
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    mats = {}
    for ax, (s, (lab, _)) in zip(axs, sides.items()):
        has = d[f"{s}_n_pfp"] > 0
        t = np.clip(d["n_charged"][has], 0, K - 1); r = np.clip(d[f"{s}_n_pfp"][has], 1, K) - 1
        Mx = np.zeros((K, K))
        np.add.at(Mx, (t, r), 1)
        Mx = Mx / np.maximum(Mx.sum(1, keepdims=True), 1); mats[s] = Mx
        ax.imshow(Mx, origin="lower", cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{lab}: P(N_PFP | N charged)", fontsize=10)
        ax.set_xlabel("reconstructed PFParticles"); ax.set_ylabel("visible charged particles")
        ax.set_xticks(range(K)); ax.set_xticklabels([str(i) for i in range(1, K)] + [f"{K}+"])
        ax.set_yticks(range(K)); ax.set_yticklabels([str(i) for i in range(K - 1)] + [f"{K - 1}+"])
    diff = mats["sur"] - mats["real"]
    axs[2].imshow(diff, origin="lower", cmap="RdBu_r", vmin=-0.1, vmax=0.1)
    for i in range(K):
        for j in range(K):
            axs[2].text(j, i, f"{diff[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    axs[2].set_title("surrogate - full sim.", fontsize=10); axs[2].set_xlabel("reconstructed PFParticles")
    axs[2].set_xticks(range(K)); axs[2].set_xticklabels([str(i) for i in range(1, K)] + [f"{K}+"])
    axs[2].set_yticks(range(K)); axs[2].set_yticklabels([str(i) for i in range(K - 1)] + [f"{K - 1}+"])
    fig.tight_layout(); fig.savefig(fig_dir / "multiplicity_confusion.png", dpi=140); plt.close(fig)
    summary["multiplicity_max_abs_diff"] = float(np.abs(diff).max())
    (pathlib.Path(a.eval_dir) / "response.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"{fig_dir}/response_muon.png, efficiency_vs_truth.png, multiplicity_confusion.png; "
          f"largest multiplicity difference {summary['multiplicity_max_abs_diff']:.3f}")


if __name__ == "__main__":
    main()
