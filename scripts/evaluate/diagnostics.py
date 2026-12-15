#!/usr/bin/env python
"""One set of generated events, every diagnostic we compare models on. Writes OUT/diagnostics.json, OUT/*.png and a
printed summary, so that v3, v4a, v4 (and what follows) are measured on the same events, seeds and classifier splits.

    python scripts/evaluate/diagnostics.py reports/nt_v4a/pfp/model.pt --stems data/ntuple/run1 --split test --out reports/diag/nt_v4a

  A  reconstruction consistency   per-row PFParticle closure with the rules (xsum/ntuple/rules.py) off, on, on without
                                  the PID rule, and on with the PID rule run either way (score from the planes, or the
                                  planes shifted to the score); with the derived columns blanked; rule violations; what
                                  each direction of the PID rule does to the planes and to the score
  B  geometry and response        short tracks, vertices and starts outside the active volume, end-point distance to the
                                  wall, muon-candidate containment vs true momentum and angle, track length vs true p
  C  joint summary closure        the summary closure (xsum/ntuple/closure.py) taken apart: held-out permutation
                                  importance, leave-one-out and grouped ablations, correlation matrices and their
                                  difference, closure by true topology and true muon kinematics, 2D residual maps
  D  event level                  flash time and vertex residuals: single and conditional AUCs, matched vs unmatched
                                  slices, vertex residual vs distance of the true vertex to the active-volume boundary

Every classifier split here is by event: all rows of an event (full sim and surrogate) land on the same side.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from xsum.ntuple import geometry as geo  # noqa: E402
from xsum.ntuple.closure import SUMMARY_NAMES, pfp_summary, truth_summary  # noqa: E402
from xsum.ntuple.dataset import NT_EVENT_FIELDS as EF  # noqa: E402
from xsum.ntuple.dataset import NT_PFP_FIELDS as F  # noqa: E402
from xsum.ntuple.dataset import NTupleDataset  # noqa: E402
from xsum.ntuple.generate import analysis_vars, generate, real_events, truth_vars  # noqa: E402
from xsum.ntuple.rules import PLANES, RULE_NAMES, broken, enforce_pfp_rules  # noqa: E402
from xsum.ntuple.train import _auc, apply_holdout, eval_loader, eval_rows, load_model  # noqa: E402

DERIVED = ["nhits", "pfpdg_track", "trk_llr_pid_score"]
GROUPS = {"counts": ["n_pfp", "n_track", "n_shower", "n_exiting"], "track geometry": ["lead_trk_len", "lead_trk_cos", "sum_trk_len"],
          "PID": ["max_trk_pid", "max_shr_pid"], "shower": ["lead_shr_energy"]}
PAIRS = [("lead_trk_len", "sum_trk_len"), ("n_track", "sum_trk_len"), ("lead_trk_len", "max_trk_pid"), ("lead_trk_len", "n_exiting"),
         ("n_track", "n_shower"), ("lead_trk_cos", "true_mu_cos"), ("lead_trk_len", "true_mu_p")]


def clf(seed, it=200):
    return HistGradientBoostingClassifier(max_iter=it, learning_rate=0.1, early_stopping=True, random_state=seed)


def grouped_auc(Xr, er, Xf, ef, train_ev, seed, it=200, model=False):
    """AUC with rows split by event: rows of events in train_ev train, the rest test (both sides)."""
    tr = np.r_[np.isin(er, train_ev), np.isin(ef, train_ev)]
    X = np.r_[Xr, Xf]; y = np.r_[np.ones(len(Xr)), np.zeros(len(Xf))]
    if tr.sum() < 20 or (~tr).sum() < 20:
        return (float("nan"), None, None) if model else float("nan")
    c = clf(seed, it).fit(X[tr], y[tr]); a = float(roc_auc_score(y[~tr], c.predict_proba(X[~tr])[:, 1]))
    return (a, c, (X[~tr], y[~tr])) if model else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--stems", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--pid-from", default="planes", choices=["planes", "score"], help="PID rule used for B-D")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--steps", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); D = {"model": a.model}

    model, tf, ptf, c = load_model(a.model, device=a.device)
    ds = NTupleDataset(a.stems, n_events=c.get("n_events")); apply_holdout(ds, c.get("holdout"))
    idx = eval_rows(ds, a.split)[: a.n]
    G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, 512, a.seed, c.get("tok_physics", False)), a.steps,
                 a.device, a.seed, rules=False)
    R = real_events(ds, idx)
    rng = np.random.default_rng(a.seed); n = len(idx)
    train_ev = rng.permutation(n)[: n // 2]
    geom = getattr(ptf, "geometry", None) is not None
    print(f"{a.model}: {n} {a.split} events\n")

    # ------------------------------------------------------------------ A
    def rows(E):
        e = np.broadcast_to(np.arange(n)[:, None], E["pmask"].shape)[E["pmask"]]
        v = np.broadcast_to(E["vtx"][:, None, :], E["pmask"].shape + (3,))[E["pmask"]]
        return E["P"][E["pmask"]], e, v
    pr, er, vr = rows(R); praw, ef, vf = rows(G)
    pon = enforce_pfp_rules(praw, a.pid_from)
    pscore = enforce_pfp_rules(praw, "score"); pplanes = enforce_pfp_rules(praw, "planes")
    pnopid = enforce_pfp_rules(praw, only=[r for r in RULE_NAMES if "llr_pid_score =" not in r])

    def mspace(P, v, s):
        x = ptf.forward(P, np.random.default_rng(s), v) if geom else ptf.forward(P, np.random.default_rng(s))
        return x[:, ptf.cont_cols]
    xr = mspace(pr, vr, a.seed)
    xoff = mspace(praw, vf, a.seed + 1)

    def blank(P):
        P = P.copy()
        for f in DERIVED:
            j = F.index(f); P[:, j] = np.where(np.isfinite(P[:, j]), 1.0, np.nan)
        return P
    var = {"rules off": praw, "rules on, PID score from planes": pplanes, "rules on, planes shifted to score": pscore,
           "rules on except the PID rule": pnopid}
    A = {"pid_from": a.pid_from, "broken_full_sim": broken(pr), "broken_surrogate_raw": broken(praw), "broken_surrogate_rules": broken(pon),
         "pfp_closure_random_rows": {}, "pfp_closure_by_event": {}}
    for k, P in var.items():
        x = xoff if P is praw else mspace(P, vf, a.seed + 1)
        A["pfp_closure_random_rows"][k] = _auc(xr, x, a.seed)
        A["pfp_closure_by_event"][k] = grouped_auc(xr, er, x, ef, train_ev, a.seed)
    A["pfp_closure_by_event_rules_on_derived_blanked"] = grouped_auc(mspace(blank(pr), vr, a.seed), er,
                                                                     mspace(blank(pon), vf, a.seed + 1), ef, train_ev, a.seed)
    # what each direction of the PID rule does: the planes (shifted when the score is kept) and the score (recomputed when
    # the planes are kept), single-column AUC against full sim, and the size of the shift near saturation
    sc = praw[:, F.index("trk_llr_pid_score")]; sat = np.abs(sc) > 0.95
    A["pid_columns"] = {}
    for f in ("trk_llr_pid_u", "trk_llr_pid_v", "trk_llr_pid_y", "trk_llr_pid_score"):
        j = F.index(f); okr = np.isfinite(pr[:, j]); one = lambda P: _auc(pr[okr, j:j + 1], P[np.isfinite(P[:, j]), j:j + 1], a.seed, 100)
        A["pid_columns"][f] = {"auc_raw": one(praw), "auc_score_kept": one(pscore), "auc_from_planes": one(pplanes),
                               "median_shift_saturated_score_kept": float(np.nanmedian(np.abs(pscore[sat, j] - praw[sat, j]))) if sat.any() else None}
    A["fraction_saturated_pid"] = float(np.mean(sat[np.isfinite(sc)]))
    D["A"] = A
    print(f"A  per-row PFParticle closure                 random rows   by event   (downstream: PID {a.pid_from})")
    for k in var:
        print(f"   {k:42s} {A['pfp_closure_random_rows'][k]:.3f}        {A['pfp_closure_by_event'][k]:.3f}")
    print(f"   rules on ({a.pid_from}), derived columns blanked             {A['pfp_closure_by_event_rules_on_derived_blanked']:.3f}")
    print("   rules broken (full sim / raw / enforced): " + "; ".join(
        f"{k} {A['broken_full_sim'][k]:.3f}/{A['broken_surrogate_raw'][k]:.3f}/{A['broken_surrogate_rules'][k]:.3f}" for k in RULE_NAMES))
    print("   PID columns, single AUC raw / score kept / from planes: " + ", ".join(
        f"{k.replace('trk_llr_pid_', '')} {v['auc_raw']:.3f}/{v['auc_score_kept']:.3f}/{v['auc_from_planes']:.3f}" for k, v in A["pid_columns"].items())
          + f"  ({A['fraction_saturated_pid']:.3f} of scores |s| > 0.95)")

    # everything below uses the rule-enforced surrogate rows
    G["P"] = G["P"].copy(); G["P"][G["pmask"]] = pon
    VR, VG, T = analysis_vars(R), analysis_vars(G), truth_vars(ds, idx)

    # ------------------------------------------------------------------ B
    inside = lambda v: np.all((v >= geo.BOX_LO) & (v <= geo.BOX_HI), -1)
    B = {}
    for side, E, P in (("full_sim", R, pr), ("surrogate", G, pon)):
        L = P[:, F.index("trk_len")]; ok = np.isfinite(L); s = (vr if side == "full_sim" else vf) + P[:, geo.START]
        end = P[:, geo.END]; d_end = np.min(np.concatenate([end - geo.BOX_LO, geo.BOX_HI - end], 1), 1)
        m = E["slice"] & E["matched"]
        B[side] = {"tracks": int(ok.sum()), "len_lt_1p2cm": float(np.mean(L[ok] < 1.2)), "len_lt_2cm": float(np.mean(L[ok] < 2)),
                   "vertex_outside_av": float(np.mean(~inside(E["vtx"][m]))), "start_outside_av": float(np.mean(~inside(s[ok]))),
                   "end_within_2cm_of_wall": float(np.mean(d_end[ok] < 2)), "end_dist_quantiles": np.nanquantile(d_end[ok], [.05, .25, .5, .75, .95]).tolist()}
    B["containment_vs_truth"] = {}
    for name, x, bins in (("true_mu_p", T["true_mu_p"], [0, .2, .3, .4, .5, .6, .8, 1, 1.5, 3]), ("true_mu_cos", T["true_mu_cos"], np.linspace(-1, 1, 9))):
        rows_ = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel_r = VR["has_mu"] & (x >= lo) & (x < hi); sel_g = VG["has_mu"] & (x >= lo) & (x < hi)
            rows_.append([lo, hi, float(VR["mu_contained"][sel_r].mean()) if sel_r.any() else None,
                          float(VG["mu_contained"][sel_g].mean()) if sel_g.any() else None, int(sel_r.sum()), int(sel_g.sum())])
        B["containment_vs_truth"][name] = rows_
    for side, V in (("full_sim", VR), ("surrogate", VG)):
        ok = V["has_mu"] & np.isfinite(T["true_mu_p"]) & np.isfinite(V["mu_len"])
        B[side]["corr_len_true_p"] = float(np.corrcoef(V["mu_len"][ok], T["true_mu_p"][ok])[0, 1]) if ok.sum() > 10 else None
        B[side]["contained_fraction"] = float(V["mu_contained"][V["has_mu"]].mean()) if V["has_mu"].any() else None
    D["B"] = B
    print(f"\nB  {'':28s} {'full sim':>9s} {'surrogate':>9s}")
    for k in ("len_lt_1p2cm", "vertex_outside_av", "start_outside_av", "end_within_2cm_of_wall", "corr_len_true_p", "contained_fraction"):
        print(f"   {k:28s} {B['full_sim'][k]:9.3f} {B['surrogate'][k]:9.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, (name, lab) in enumerate((("true_mu_p", "true muon momentum (GeV/c)"), ("true_mu_cos", "true muon cos(theta)"))):
        rr = np.array([[r[0], r[1], np.nan if r[2] is None else r[2], np.nan if r[3] is None else r[3]] for r in B["containment_vs_truth"][name]])
        x = (rr[:, 0] + rr[:, 1]) / 2
        ax[i].plot(x, rr[:, 2], "ko-", label="full sim."); ax[i].plot(x, rr[:, 3], "o--", color="C1", label="surrogate")
        ax[i].set_xlabel(lab); ax[i].set_ylabel("muon candidate contained"); ax[i].legend()
    for side, V, col in (("full sim.", VR, "k"), ("surrogate", VG, "C1")):
        ok = V["has_mu"] & np.isfinite(T["true_mu_p"])
        pb = np.array([.1, .2, .3, .4, .5, .6, .8, 1, 1.5, 3]); med = [np.nanmedian(V["mu_len"][ok & (T["true_mu_p"] >= lo) & (T["true_mu_p"] < hi)])
                                                                     if (ok & (T["true_mu_p"] >= lo) & (T["true_mu_p"] < hi)).any() else np.nan for lo, hi in zip(pb[:-1], pb[1:])]
        ax[2].plot((pb[:-1] + pb[1:]) / 2, med, "o-" if col == "k" else "o--", color=col, label=side)
    ax[2].set_xlabel("true muon momentum (GeV/c)"); ax[2].set_ylabel("median muon-candidate length (cm)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(out / "B_containment_length.png", dpi=130); plt.close(fig)

    # ------------------------------------------------------------------ C
    sel = np.where(R["slice"] & G["slice"] & R["matched"] & G["matched"])[0]
    Sr, Sf = pfp_summary(R["P"][sel], R["pmask"][sel]), pfp_summary(G["P"][sel], G["pmask"][sel])
    X = truth_summary(ds, idx[sel]); tv = {"true_mu_cos": np.nan_to_num(T["true_mu_cos"][sel], nan=-2), "true_mu_p": np.nan_to_num(T["true_mu_p"][sel], nan=-1)}
    ev = np.arange(len(sel)); tr_ev = rng.permutation(len(sel))[: len(sel) // 2]
    base, model_c, held = grouped_auc(Sr, ev, Sf, ev, tr_ev, a.seed, model=True)
    C = {"n_events": int(len(sel)), "summary_only": base,
         "truth_plus_summary": grouped_auc(np.c_[X, Sr], ev, np.c_[X, Sf], ev, tr_ev, a.seed)}
    pi = permutation_importance(model_c, held[0], held[1], scoring="roc_auc", n_repeats=5, random_state=a.seed)
    C["permutation_importance"] = {nm: float(v) for nm, v in zip(SUMMARY_NAMES, pi.importances_mean)}
    C["leave_one_out"] = {nm: grouped_auc(np.delete(Sr, j, 1), ev, np.delete(Sf, j, 1), ev, tr_ev, a.seed) for j, nm in enumerate(SUMMARY_NAMES)}
    C["leave_group_out"] = {g: grouped_auc(np.delete(Sr, [SUMMARY_NAMES.index(x) for x in v], 1), ev,
                                           np.delete(Sf, [SUMMARY_NAMES.index(x) for x in v], 1), ev, tr_ev, a.seed) for g, v in GROUPS.items()}
    C["only_group"] = {g: grouped_auc(Sr[:, [SUMMARY_NAMES.index(x) for x in v]], ev, Sf[:, [SUMMARY_NAMES.index(x) for x in v]], ev, tr_ev, a.seed)
                       for g, v in GROUPS.items()}
    # closure by category (summary only, within each category, split by event)
    # categories from the truth only, which both sides share (a full-sim label such as its n_track would separate the
    # surrogate events that land in another category by that alone)
    tp, tc = T["true_mu_p"][sel], T["true_mu_cos"][sel]
    cats = {"true charged (visible)": np.clip(T["n_charged"][sel], 0, 3).astype(int),
            "true protons": np.clip((ds.cls[idx[sel]] == 6).sum(1), 0, 2), "true charged pions": np.clip(np.isin(ds.cls[idx[sel]], (8, 9)).sum(1), 0, 1),
            "true muon p (GeV/c)": np.digitize(np.nan_to_num(tp, nan=-1), [0, 0.3, 0.6, 1.0]),
            "true muon cos": np.digitize(np.nan_to_num(tc, nan=-2), [-1, 0, 0.5, 0.85])}
    names = {"true charged (visible)": ["0", "1", "2", "3+"], "true protons": ["0", "1", "2+"], "true charged pions": ["0", "1+"],
             "true muon p (GeV/c)": ["no mu", "<0.3", "0.3-0.6", "0.6-1", ">1"], "true muon cos": ["no mu", "<0", "0-0.5", "0.5-0.85", ">0.85"]}
    C["by_category"] = {}
    for cname, lab in cats.items():
        C["by_category"][cname] = {names[cname][int(k)]: {"n": int((lab == k).sum()), "auc": grouped_auc(Sr[lab == k], ev[lab == k], Sf[lab == k], ev[lab == k], tr_ev, a.seed)}
                                   for k in np.unique(lab)}
    cr, cf = np.corrcoef(Sr.T), np.corrcoef(Sf.T); C["corr_diff_max"] = float(np.nanmax(np.abs(cf - cr)))
    iu = np.triu_indices(len(SUMMARY_NAMES), 1); top = np.argsort(-np.abs((cf - cr)[iu]))[:6]
    C["corr_diff_top"] = [(SUMMARY_NAMES[iu[0][k]], SUMMARY_NAMES[iu[1][k]], float(cr[iu][k]), float(cf[iu][k])) for k in top]
    D["C"] = C
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for k, (M, t) in enumerate(((cr, "full sim."), (cf, "surrogate"), (cf - cr, "surrogate - full sim."))):
        im = ax[k].imshow(M, cmap="RdBu_r", vmin=-1 if k < 2 else -0.2, vmax=1 if k < 2 else 0.2)
        ax[k].set_xticks(range(len(SUMMARY_NAMES)), SUMMARY_NAMES, rotation=60, ha="right", fontsize=8)
        ax[k].set_yticks(range(len(SUMMARY_NAMES)), SUMMARY_NAMES, fontsize=8); ax[k].set_title(t); fig.colorbar(im, ax=ax[k], fraction=0.046)
    fig.tight_layout(); fig.savefig(out / "C_correlations.png", dpi=130); plt.close(fig)
    val = lambda S, nm: tv[nm] if nm in tv else S[:, SUMMARY_NAMES.index(nm)]
    fig, ax = plt.subplots(2, len(PAIRS), figsize=(3.2 * len(PAIRS), 6.2))
    for k, (u, w) in enumerate(PAIRS):
        xr_, yr_, xf_, yf_ = val(Sr, u), val(Sr, w), val(Sf, u), val(Sf, w)
        xs = np.r_[xr_, xf_]; ys = np.r_[yr_, yf_]
        bx = np.unique(np.quantile(xs, np.linspace(0, 1, 13))); by = np.unique(np.quantile(ys, np.linspace(0, 1, 13)))
        Hr = np.histogram2d(xr_, yr_, [bx, by])[0]; Hf = np.histogram2d(xf_, yf_, [bx, by])[0]
        ax[0, k].imshow(Hr.T, origin="lower", aspect="auto", cmap="Greys"); ax[0, k].set_title(f"{u} vs {w}", fontsize=8)
        pull = (Hf - Hr) / np.sqrt(np.maximum(Hf + Hr, 1))
        im = ax[1, k].imshow(pull.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-5, vmax=5)
        ax[1, k].set_xlabel(u + " (quantile bins)", fontsize=7); ax[1, k].set_ylabel(w, fontsize=7)
    ax[0, 0].set_ylabel("full sim. counts"); fig.colorbar(im, ax=ax[1, -1], fraction=0.046, label="(surr. - full) / sqrt(sum)")
    fig.tight_layout(); fig.savefig(out / "C_pairs.png", dpi=130); plt.close(fig)
    print(f"\nC  summary closure {C['summary_only']:.3f} (truth + summary {C['truth_plus_summary']:.3f}), {len(sel)} events, split by event")
    print("   permutation importance: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(C["permutation_importance"].items(), key=lambda x: -x[1])[:5]))
    print("   leave one out:          " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(C["leave_one_out"].items(), key=lambda x: x[1])[:5]))
    print("   leave group out:        " + ", ".join(f"{k} {v:.3f}" for k, v in C["leave_group_out"].items()))
    print("   only group:             " + ", ".join(f"{k} {v:.3f}" for k, v in C["only_group"].items()))
    for cname, d in C["by_category"].items():
        print(f"   by {cname:26s} " + ", ".join(f"{k}: {v['auc']:.3f} (n {v['n']})" for k, v in d.items()))
    print("   largest correlation differences (full -> surr.): " + "; ".join(f"{u}~{w} {x:.2f}->{y:.2f}" for u, w, x, y in C["corr_diff_top"][:4]))

    # ------------------------------------------------------------------ D
    Dv = {}
    j = {f: EF.index(f) for f in ("flash_time", "flash_z", "dvtx_x", "dvtx_y", "dvtx_z", "vtx_z")}
    for grp, m in (("matched", R["slice"] & G["slice"] & R["matched"] & G["matched"]),
                   ("unmatched", R["slice"] & G["slice"] & ~R["matched"] & ~G["matched"])):
        e = np.where(m)[0]
        if len(e) < 50:
            continue
        er_, ef_ = R["event"][e], G["event"][e]; tr = rng.permutation(len(e))[: len(e) // 2]; ev_ = np.arange(len(e))
        truth_v = ds.ctx[idx[e]]
        sets = {"flash_time": [j["flash_time"]], "flash_time + flash_z": [j["flash_time"], j["flash_z"]],
                "flash_time + reco vertex": [j["flash_time"]], "flash_time + true vertex": [j["flash_time"]], "reco vertex": []}
        res = {}
        for nm, cols in sets.items():
            xr_, xf_ = er_[:, cols], ef_[:, cols]
            if "reco vertex" in nm:
                xr_, xf_ = np.c_[xr_, R["vtx"][e]], np.c_[xf_, G["vtx"][e]]
            if "true vertex" in nm:
                xr_, xf_ = np.c_[xr_, truth_v], np.c_[xf_, truth_v]
            res[nm] = grouped_auc(np.nan_to_num(xr_, nan=-999), ev_, np.nan_to_num(xf_, nan=-999), ev_, tr, a.seed, it=100)
        Dv[grp] = res
    m = np.where(R["slice"] & G["slice"] & R["matched"] & G["matched"])[0]
    tvtx = ds.ctx[idx[m]]; dwall = np.min(np.concatenate([tvtx - geo.BOX_LO, geo.BOX_HI - tvtx], 1), 1)
    rows_ = []
    for lo, hi in ((-1e9, 0), (0, 10), (10, 30), (30, 60), (60, 1e9)):
        s = (dwall >= lo) & (dwall < hi)
        if s.sum() < 20:
            continue
        r_ = np.linalg.norm(R["vtx"][m][s] - tvtx[s], axis=1); f_ = np.linalg.norm(G["vtx"][m][s] - tvtx[s], axis=1)
        rows_.append({"true_vertex_to_wall_cm": [lo, hi], "n": int(s.sum()), "median_residual_full": float(np.nanmedian(r_)),
                      "median_residual_surr": float(np.nanmedian(f_)), "q90_full": float(np.nanquantile(r_, .9)), "q90_surr": float(np.nanquantile(f_, .9)),
                      "reco_outside_av_full": float(np.mean(~inside(R["vtx"][m][s]))), "reco_outside_av_surr": float(np.mean(~inside(G["vtx"][m][s])))})
    Dv["vertex_residual_vs_wall"] = rows_
    D["D"] = Dv
    print("\nD  event-level AUCs (split by event)")
    for grp in ("matched", "unmatched"):
        if grp in Dv:
            print(f"   {grp:9s} " + ", ".join(f"{k} {v:.3f}" for k, v in Dv[grp].items()))
    print("   vertex residual vs true-vertex distance to the AV boundary (median cm full/surr, reco outside AV full/surr):")
    for r_ in rows_:
        lo, hi = r_["true_vertex_to_wall_cm"]
        print(f"     [{lo:>6.0f}, {hi:>6.0f}) n {r_['n']:6d}  {r_['median_residual_full']:.2f} / {r_['median_residual_surr']:.2f}   "
              f"{r_['reco_outside_av_full']:.3f} / {r_['reco_outside_av_surr']:.3f}")

    (out / "diagnostics.json").write_text(json.dumps(D, indent=1, default=float))
    print(f"\nwritten: {out}/diagnostics.json, B_containment_length.png, C_correlations.png, C_pairs.png")


if __name__ == "__main__":
    main()
