"""Surrogate events in raw NTuple units, and the analysis-level quantities built from them.

generate() is the one place where the model is sampled: the evaluation, the ensemble and holdout studies and the
PeLEE writer all go through it, so they all see the same events. analysis_vars() and truth_vars() turn a set of events
(real or surrogate) into what an analysis looks at: the cut-flow flags, the muon candidate's length, angle and momentum,
the PFParticle multiplicities; and on the truth side the muon and the number of visible charged particles.
"""
from __future__ import annotations

import numpy as np
import torch

from ..constants import PDG_CLASS
from ..models.surrogate import N_PFP_CLASSES
from ..train.event_stage import to_dev
from .cutflow import (MUON_LENGTH_CUT, MUON_PID_CUT, MUON_TRACK_SCORE_CUT, MUON_VTX_DISTANCE_CUT, PCV, inside,
                      numu_cc_cuts)
from .dataset import NT_EVENT_FIELDS, NT_PFP_FIELDS as F
from .rules import enforce_pfp_rules

TOPO = NT_EVENT_FIELDS.index("topological_score")
MU, MU_BAR, PROTON, PI_P, PI_M = PDG_CLASS[13], PDG_CLASS[-13], PDG_CLASS[2212], PDG_CLASS[211], PDG_CLASS[-211]
# visible charged particles for the multiplicity comparison: kinetic energy above these (GeV)
KE_MIN = {MU: 0.0, MU_BAR: 0.0, PROTON: 0.04, PI_P: 0.02, PI_M: 0.02}


def cosmic_pool(ds, idx, need, rng):
    """For each event in `need` (a sampled slice that is not neutrino-dominated), the row of a real training-split event
    whose slice is cosmic-dominated, drawn from the same side of the active-volume boundary; -1 elsewhere. A cosmic slice
    says nothing about the neutrino, so its record (vertex, scores, PFParticles) is taken whole from the pool rather than
    generated, the design of the open-sample technote and the way XSuM-MINERvA draws its dead-time variable. Drawing it
    keeps what a flow would smear: cosmic vertices piled up on the detector walls, outside the fiducial volume."""
    pool = (ds.split == 0) & ds.has_slice & ~ds.matched
    out = np.full(len(idx), -1); av = ds.in_active_volume[idx]
    for side in (False, True):
        cand = np.where(pool & (ds.in_active_volume == side))[0]; w = need & (av == side)
        if len(cand) and w.any():
            out[w] = rng.choice(cand, int(w.sum()))
    return out


@torch.no_grad()
def _sample(model, ld, n_steps, device, seed):
    torch.manual_seed(seed); acc = {}; N = 0
    for b in ld:
        s = model.sample(to_dev(b, device), n_steps)
        for k, v in s.items(): acc.setdefault(k, []).append(v.cpu())
        if "pfp" in s: N = max(N, s["pfp"].shape[1])
    out = {k: torch.cat(v).numpy() for k, v in acc.items() if k not in ("pfp", "pmask")}
    if "pfp" in acc:
        out["pfp"] = torch.cat([torch.nn.functional.pad(p, (0, 0, 0, N - p.shape[1])) for p in acc["pfp"]]).numpy()
        out["pmask"] = torch.cat([torch.nn.functional.pad(p, (0, N - p.shape[1])) for p in acc["pmask"]]).numpy().astype(bool)
    return out


def generate(model, tf, ptf, ds, idx, ld, n_steps=64, device="cuda", seed=0, pool=True, rules=True):
    """Surrogate events for ds rows idx (ld iterates over exactly those rows, in order), decoded to raw NTuple units.
    Returns slice / matched / nue / flash [n] bools, npfp [n] (class 0..9, i.e. N_PFP - 1), event [n, 16] (NaN where a
    column does not exist), vtx [n, 3] (absolute reconstructed vertex), P [n, W, 59], pmask [n, W], pick [n] (pool row or
    -1), and the raw model outputs as S. rules: apply xsum.ntuple.rules to the generated PFParticle rows (the exact
    relations between columns that every real row obeys)."""
    S = _sample(model, ld, n_steps, device, seed)
    sl = S["slice"].astype(bool); matched = S["cflags"][:, 0] > 0
    ev = tf.inverse(S["x"], S["dmask"])
    nue = S["cflags"][:, 1] > 0; flash = S["cflags"][:, 2] > 0; npfp = S["npfp"].astype(np.int64).copy()
    pick = cosmic_pool(ds, idx, sl & ~matched, np.random.default_rng(seed + 1)) if pool else np.full(len(idx), -1)
    pw = pick >= 0
    if pw.any():
        ev[pw] = ds.event[pick[pw]]; nue[pw] = ds.is_nue_slice[pick[pw]]; flash[pw] = ds.flash_found[pick[pw]]
        npfp[pw] = np.clip(ds.n_pfp[pick[pw]] - 1, 0, N_PFP_CLASSES - 1)
    vtx = np.where(matched[:, None], ds.ctx[idx] + ev[:, 0:3], ev[:, 3:6])
    vtx[~sl] = np.nan; ev[~sl] = np.nan
    G = {"slice": sl, "matched": matched & sl, "nue": nue & sl, "flash": flash & sl, "npfp": npfp, "event": ev,
         "vtx": vtx, "pick": pick, "S": S}
    if ptf is not None and "pfp" in S:
        n = len(idx); w = S["pfp"].shape[1]; W = max(w, ds.pfp.shape[1])
        P = np.full((n, W, len(F)), np.nan); pm = np.zeros((n, W), bool)
        pm[:, :w] = S["pmask"] & sl[:, None]
        if pm.any():
            P[pm] = ptf.inverse(S["pfp"][pm[:, :w]], np.broadcast_to(vtx[:, None, :], pm.shape + (3,))[pm])
            if rules:
                P[pm] = enforce_pfp_rules(P[pm])
        if pw.any():
            k = ds.pfp.shape[1]; P[pw] = np.nan; pm[pw] = False
            P[pw, :k] = ds.pfp[pick[pw]]; pm[pw, :k] = ds.pfp_mask[pick[pw]]
        G["P"], G["pmask"] = P, pm
    return G


def real_events(ds, idx):
    """The full-simulation counterpart of generate()'s output, for the same rows."""
    has = ds.has_slice[idx]
    return {"slice": has, "matched": ds.matched[idx], "nue": ds.is_nue_slice[idx], "flash": ds.flash_found[idx],
            "npfp": np.clip(ds.n_pfp[idx] - 1, 0, N_PFP_CLASSES - 1), "event": np.where(has[:, None], ds.event[idx], np.nan),
            "vtx": ds.reco_vtx[idx], "P": ds.pfp[idx], "pmask": ds.pfp_mask[idx]}


def analysis_vars(E):
    """Per event: the cumulative nu_mu CC cut-flow flags [n, 5]; the muon candidate (the longest track passing the
    candidate cuts) with its length, cos(theta) to the beam, momentum (by range if it stops inside the PCV, by multiple
    scattering otherwise) and containment; the numbers of primary PFParticles and of primary tracks (score > 0.5)."""
    P, pm = E["P"], E["pmask"]; col = lambda f: P[..., F.index(f)]
    passed = numu_cc_cuts(E["slice"], E["vtx"], E["event"][:, TOPO], P, pm)
    prim = pm & (col("generation") == 2)
    with np.errstate(invalid="ignore"):
        cand = (prim & (col("trk_score") > MUON_TRACK_SCORE_CUT) & (col("trk_distance") < MUON_VTX_DISTANCE_CUT)
                & (col("trk_len") > MUON_LENGTH_CUT) & (col("trk_llr_pid_score") > MUON_PID_CUT))
        n_trk = (prim & (col("trk_score") > 0.5)).sum(1)
    L = np.where(cand, np.nan_to_num(col("trk_len"), nan=-1), -1.0); k = L.argmax(1); has_mu = cand.any(1)
    r = np.arange(len(P))
    end = np.stack([col("trk_end_x"), col("trk_end_y"), col("trk_end_z")], -1)[r, k]
    contained = inside(end, PCV)
    p = np.where(contained, col("trk_range_muon_mom")[r, k], col("trk_mcs_muon_mom")[r, k])
    nan = lambda a: np.where(has_mu, a, np.nan)
    return {"passed": passed, "has_mu": has_mu, "mu_len": nan(col("trk_len")[r, k]), "mu_cos": nan(col("trk_dir_z")[r, k]),
            "mu_p": nan(p), "mu_contained": has_mu & contained, "n_prim": prim.sum(1), "n_trk": n_trk}


def truth_vars(ds, idx):
    """The leading muon's momentum and cos(theta) (NaN without one), and the number of visible charged particles."""
    cls, feat = ds.cls[idx], ds.feat[idx]; ke = feat[..., 0]
    mu = (cls == MU) | (cls == MU_BAR)
    k = np.where(mu, ke, -1.0).argmax(1); r = np.arange(len(idx)); has = mu.any(1)
    m_mu = 0.1056584; t = ke[r, k]
    p = np.sqrt(np.maximum(t * (t + 2 * m_mu), 0.0))
    vis = np.zeros(cls.shape, bool)
    for c, kmin in KE_MIN.items():
        vis |= (cls == c) & (ke > kmin)
    return {"true_mu_p": np.where(has, p, np.nan), "true_mu_cos": np.where(has, feat[r, k, 3], np.nan),
            "n_charged": vis.sum(1)}
