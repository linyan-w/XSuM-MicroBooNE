"""Rules that hold exactly between PFParticle columns in the NTuples, and their enforcement on generated rows.

The PFParticle flow draws every column, so a generated row can break a relation that no real row breaks, and a
classifier (or an analysis cut that combines the columns) notices. The rules, all checked on the NTuples:

  nhits               = nhits_u + nhits_v + nhits_y
  trk_dir             is a unit vector
  pfpdg_track         = (trk_score > 0.5)
  trk_llr_pid_score   = (2 / 3.14159266) * atan((trk_llr_pid_u + trk_llr_pid_v + trk_llr_pid_y) / 100)
                        (searchingfornues TrackAnalysis_tool.cc; the constant is theirs)
  shr_llr_pid_score   in (-1, 1)

enforce_pfp_rules applies them to decoded rows. For the PID pair, pid_from="planes" (the default) recomputes the score
from the planes, as the reconstruction does; pid_from="score" keeps the generated score and shifts the per-plane values
to sum to it. The second looked tempting (the score is the analysis variable) but the diagnostics say no: shifting the
planes makes every plane less realistic on v3, v4a and v4 alike, and the per-row closure worse.
"""
from __future__ import annotations

import numpy as np

from .dataset import NT_PFP_FIELDS as F

I = {f: F.index(f) for f in F}
DIR = [I["trk_dir_x"], I["trk_dir_y"], I["trk_dir_z"]]
PLANES = [I["trk_llr_pid_u"], I["trk_llr_pid_v"], I["trk_llr_pid_y"]]
NHITS = [I["nhits_u"], I["nhits_v"], I["nhits_y"]]
PI_PELEE = 3.14159266
RULE_NAMES = ["nhits = u + v + y", "|trk_dir| = 1", "pfpdg_track = (trk_score > 0.5)", "trk_llr_pid_score = f(planes)",
              "shr_llr_pid_score in (-1, 1)"]


def pid_score(planes_sum):
    return np.arctan(planes_sum / 100.0) * 2 / PI_PELEE


def broken(P):
    """Fraction of rows breaking each rule, where its columns exist."""
    out = {}
    with np.errstate(invalid="ignore"):
        s = P[:, NHITS].sum(1); ok = np.isfinite(s) & np.isfinite(P[:, I["nhits"]])
        out[RULE_NAMES[0]] = float(np.mean(np.abs(P[ok, I["nhits"]] - s[ok]) > 0.5))
        n = np.linalg.norm(P[:, DIR], axis=1); ok = np.isfinite(n)
        out[RULE_NAMES[1]] = float(np.mean(np.abs(n[ok] - 1) > 1e-3))
        sc, pg = P[:, I["trk_score"]], P[:, I["pfpdg_track"]]; ok = np.isfinite(sc) & np.isfinite(pg)
        out[RULE_NAMES[2]] = float(np.mean((sc[ok] > 0.5) != (pg[ok] > 0.5)))
        ps = pid_score(P[:, PLANES].sum(1)); t = P[:, I["trk_llr_pid_score"]]; ok = np.isfinite(ps) & np.isfinite(t)
        out[RULE_NAMES[3]] = float(np.mean(np.abs(ps[ok] - t[ok]) > 1e-3))
        v = P[:, I["shr_llr_pid_score"]]; ok = np.isfinite(v)
        out[RULE_NAMES[4]] = float(np.mean(np.abs(v[ok]) >= 1))
    return out


def enforce_pfp_rules(P, pid_from="planes", only=None):
    """A copy of the rows [n, 59] (raw units) with the rules applied; only: a subset of RULE_NAMES (default all)."""
    P = np.array(P, np.float64); use = set(RULE_NAMES if only is None else only)
    with np.errstate(invalid="ignore", divide="ignore"):
        if RULE_NAMES[0] in use:
            s = P[:, NHITS].sum(1); P[:, I["nhits"]] = np.where(np.isfinite(s), s, P[:, I["nhits"]])
        if RULE_NAMES[1] in use:
            d = P[:, DIR]; n = np.linalg.norm(d, axis=1, keepdims=True); P[:, DIR] = np.where(n > 0, d / n, d)
        if RULE_NAMES[2] in use:
            sc = P[:, I["trk_score"]]; P[:, I["pfpdg_track"]] = np.where(np.isfinite(sc), (sc > 0.5).astype(float), P[:, I["pfpdg_track"]])
        if RULE_NAMES[3] in use:
            pl = P[:, PLANES]; fin = np.isfinite(pl); k = fin.sum(1)
            if pid_from == "planes":
                ps = pid_score(np.where(fin, pl, 0.0).sum(1))
                P[:, I["trk_llr_pid_score"]] = np.where(k > 0, ps, P[:, I["trk_llr_pid_score"]])
            else:
                sc = np.clip(P[:, I["trk_llr_pid_score"]], -0.9999, 0.9999)
                target = 100.0 * np.tan(sc * PI_PELEE / 2)
                delta = (target - np.where(fin, pl, 0.0).sum(1)) / np.maximum(k, 1)
                ok = (k > 0) & np.isfinite(target)
                P[:, PLANES] = np.where(fin & ok[:, None], pl + delta[:, None], pl)
                P[:, I["trk_llr_pid_score"]] = np.where(ok, sc, P[:, I["trk_llr_pid_score"]])
        if RULE_NAMES[4] in use:
            P[:, I["shr_llr_pid_score"]] = np.clip(P[:, I["shr_llr_pid_score"]], -0.9999, 0.9999)
    return P
