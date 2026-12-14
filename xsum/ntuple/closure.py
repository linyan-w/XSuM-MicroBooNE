"""PFParticle summary closure: the MicroBooNE counterpart of XSuM-MINERvA's prong closure (closure_prongs in its
metrics_tier2.json, built in xsum/train/prong_stage.py there).

The per-row PFParticle closure (classifier_auc_pfp) hands the classifier every PFParticle with all its columns, a much
harder test than MINERvA's, which classifies a handful of per-event summaries of the prongs. This module computes the
like-for-like number: ten per-event summaries of the PFParticles, classified

    summary only          the summaries alone (MINERvA: event_summary_only, 0.518)
    truth + summary       with the true final state next to them (MINERvA: truth_plus_event_summary, 0.512)
    truth + vertex        the true final state and the reconstructed vertex residual (MINERvA: truth_plus_vertex_z, 0.511)

with the classifier recipe and the event-level split of MINERvA's: an event's full-sim row and its surrogate row
always land in the same half, so the classifier never meets in testing an event it learnt in training. --null refits
with the labels swapped in a random half of the events give the spread expected for indistinguishable samples.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ..constants import PDG_CLASS
from .cutflow import PCV
from .dataset import NT_PFP_FIELDS as F

SUMMARY_NAMES = ["n_pfp", "n_track", "n_shower", "n_exiting", "lead_trk_len", "lead_trk_cos", "sum_trk_len",
                 "max_trk_pid", "lead_shr_energy", "max_shr_pid"]
TRUTH_CLASSES = {"mu": (PDG_CLASS[13], PDG_CLASS[-13]), "p": (PDG_CLASS[2212],), "pipm": (PDG_CLASS[211], PDG_CLASS[-211]),
                 "pi0": (PDG_CLASS[111],), "gamma": (PDG_CLASS[22],), "e": (PDG_CLASS[11], PDG_CLASS[-11]), "n": (PDG_CLASS[2112],)}


def pfp_summary(P, pmask):
    """[n, 10] per-event summaries of the PFParticles (P [n, W, 59] raw NTuple units, pmask [n, W]). A track is a
    PFParticle with trk_score > 0.5, a shower the rest; exiting = a track whose end lies outside the containment volume."""
    c = lambda f: P[..., F.index(f)]
    with np.errstate(invalid="ignore"):
        trk = pmask & (np.nan_to_num(c("trk_score"), nan=0.0) > 0.5); shr = pmask & ~trk
        end = np.stack([c("trk_end_x"), c("trk_end_y"), c("trk_end_z")], -1)
        inside = np.all([(end[..., a] > lo) & (end[..., a] < hi) for a, (lo, hi) in enumerate(PCV)], 0)
        L = np.where(trk, np.nan_to_num(c("trk_len"), nan=0.0), -1.0)
        k = L.argmax(1); r = np.arange(len(P)); has_trk = trk.any(1)
        E = np.where(shr, np.nan_to_num(c("shr_energy_y"), nan=0.0), -1.0)
        out = np.stack([pmask.sum(1), trk.sum(1), shr.sum(1), (trk & ~inside).sum(1),
                        np.where(has_trk, L[r, k], -1.0), np.where(has_trk, np.nan_to_num(c("trk_dir_z")[r, k], nan=-2.0), -2.0),
                        np.where(trk, np.nan_to_num(c("trk_len"), nan=0.0), 0.0).sum(1),
                        np.where(trk, np.nan_to_num(c("trk_llr_pid_score"), nan=-2.0), -2.0).max(1),
                        E.max(1), np.where(shr, np.nan_to_num(c("shr_llr_pid_score"), nan=-2.0), -2.0).max(1)], 1)
    return out.astype(np.float64)


def truth_summary(ds, idx):
    """[n, 24] the true final state: count, summed and maximum kinetic energy per class, the true muon's cos(theta),
    and the true vertex."""
    cls, T, m = ds.cls[idx], ds.feat[idx][..., 0], ds.mask[idx]
    cols = []
    for codes in TRUTH_CLASSES.values():
        s = m & np.isin(cls, codes)
        cols += [s.sum(1), (T * s).sum(1), np.where(s, T, 0.0).max(1)]
    mu = m & np.isin(cls, TRUTH_CLASSES["mu"]); k = np.where(mu, T, -1.0).argmax(1)
    cols.append(np.where(mu.any(1), ds.feat[idx][np.arange(len(idx)), k, 3], -2.0))
    return np.concatenate([np.stack(cols, 1), ds.ctx[idx]], 1).astype(np.float64)


def _fit(Xr, Xf, train, seed, max_iter=200):
    """AUC of a boosted-tree classifier separating Xr (label 1) from Xf (label 0), rows paired by event: trained on the
    events in `train`, scored on the rest."""
    X = np.r_[Xr, Xf]; y = np.r_[np.ones(len(Xr)), np.zeros(len(Xf))]; tr = np.r_[train, train]
    c = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, early_stopping=True, random_state=seed).fit(X[tr], y[tr])
    return float(roc_auc_score(y[~tr], c.predict_proba(X[~tr])[:, 1]))


def summary_closure(Sr, Sf, X, Vr, Vf, seed=0, null=0):
    """Sr, Sf [n, 10] summaries of the same n events (full sim, surrogate); X [n, k] their truth; Vr, Vf [n, 3] the
    reconstructed vertex minus the true one. Returns the three AUCs, the single-summary AUCs, and with null > 0 the
    mean and spread of label-swapped refits of the summary-only test."""
    n = len(Sr); rng = np.random.default_rng(seed); train = np.zeros(n, bool); train[rng.permutation(n)[: n // 2]] = True
    out = {"n_events": int(n),
           "summary_only": _fit(Sr, Sf, train, seed),
           "truth_plus_summary": _fit(np.c_[X, Sr], np.c_[X, Sf], train, seed),
           "truth_plus_vertex": _fit(np.c_[X, Vr], np.c_[X, Vf], train, seed),
           "by_summary": {nm: _fit(Sr[:, j:j + 1], Sf[:, j:j + 1], train, seed, max_iter=100) for j, nm in enumerate(SUMMARY_NAMES)}}
    if null:
        a = []
        for k in range(null):
            g = np.random.default_rng(seed + 100 + k); swap = g.random(n) < 0.5
            a.append(_fit(np.where(swap[:, None], Sf, Sr), np.where(swap[:, None], Sr, Sf), train, seed + k))
        out["null_summary_only"] = {"mean": float(np.mean(a)), "std": float(np.std(a)), "k": null}
    return out


def closure_from_generated(ds, idx, R, G, seed=0, null=0, matched_only=True):
    """The summary closure for evaluate(): events with a slice on both sides (matched to the neutrino on both sides
    with matched_only, so that pooled cosmic slices, copied from real events, do not dilute the test)."""
    both = R["slice"] & G["slice"]
    if matched_only:
        both &= R["matched"] & G["matched"]
    sel = np.where(both)[0]
    if len(sel) < 40:
        return {"n_events": int(len(sel))}
    Sr, Sf = pfp_summary(R["P"][sel], R["pmask"][sel]), pfp_summary(G["P"][sel], G["pmask"][sel])
    X = truth_summary(ds, idx[sel]); t = ds.ctx[idx[sel]]
    return summary_closure(Sr, Sf, X, R["vtx"][sel] - t, G["vtx"][sel] - t, seed, null)
