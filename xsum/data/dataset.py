"""Event-level arrays over the slimmed Parquet files (scripts/curate/slim.py, and slim_hits.py for the hit columns).

One EventDataset holds every event of one or more stems, aligned by row:
  input     cls [N, n_max], feat [N, n_max, 4] = (kinetic energy GeV, unit direction), mask [N, n_max], ctx [N, 3] = nu_vtx,
            n_prim [N]; primaries sorted by kinetic energy, the n_max most energetic kept
  flags     has_slice, matched (slice vertex within MATCH_CM of the space-charge-corrected truth), is_nue_slice
            (slice_pdg 12), flash_found (a flash in the beam window)
  event     [N, 9] EVENT_FIELDS, NaN where a column does not exist (no slice; no flash)
  pfp       [N, N_PFP_MAX, 16] PFP_FIELDS, NaN beyond the event's PFParticles (and in the hit columns without hits files)
  split     [N] 0/1/2 by (run, subrun), so overlay-correlated events stay together
  in_active_volume, is_cc, nu_pdg, nu_energy, event_id [N, 3] for selections and validation

Rebuilt for the public repository from the tests, the technote and every caller, since the original module
never made it into a push (the old data/ ignore rule quietly swallowed it).
"""
from __future__ import annotations

import pathlib

import awkward as ak
import numpy as np

MATCH_CM = 10.0
N_PFP_MAX = 10
N_PLANES = 3
EVENT_FIELDS = ["dvtx_x", "dvtx_y", "dvtx_z", "nu_score", "flashmatch_score", "flash_pe", "flash_y", "flash_z", "flash_time"]
PFP_FIELDS = ["trkshr_score", "dx", "dy", "dz"] + [f"{q}_p{p}" for p in range(N_PLANES) for q in ("nhits", "charge", "dwire", "dtick")]


def split_by_subrun(run, subrun, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> np.ndarray:
    """Split 0/1/2 per (run, subrun): the subruns are shuffled and cut by their cumulative event count."""
    key = np.asarray(run, np.int64) * 1_000_000 + np.asarray(subrun, np.int64)
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    cum = np.cumsum(cnt[order]) / cnt.sum()
    edges = np.cumsum(np.asarray(fractions, float) / np.sum(fractions))
    split_sorted = np.searchsorted(edges[:-1], cum - 0.5 * cnt[order] / cnt.sum(), side="right")
    split_of = np.empty(len(uniq), np.int8); split_of[order] = split_sorted
    return split_of[inv.ravel()]


def _np(a, dtype=None):
    out = ak.to_numpy(a)
    return out.astype(dtype) if dtype is not None else out


def _pad(jagged, n, fill, dtype, inner=None):
    """Jagged [N, var] (or [N, var, k]) -> dense [N, n] (or [N, n, k]), truncated at n, padded with fill.
    `inner` = k for lists of fixed-size vectors, so an all-empty input still gets its last axis."""
    N = len(jagged)
    counts = np.asarray(ak.to_numpy(ak.num(jagged, axis=1)), np.int64)
    flat = np.asarray(ak.to_numpy(ak.flatten(jagged, axis=1)), dtype=dtype)
    tail = flat.shape[1:] if flat.ndim > 1 else ((inner,) if inner and len(flat) == 0 else ())
    out = np.full((N, n) + tail, fill, dtype=dtype)
    if len(flat):
        rows = np.repeat(np.arange(N), counts)
        pos = np.arange(len(flat)) - np.repeat(np.cumsum(counts) - counts, counts)
        keep = pos < n
        out[rows[keep], pos[keep]] = flat[keep]
    return out


class EventDataset:
    def __init__(self, stems, active_only: bool = False, n_max: int = 64, split_seed: int = 0):
        stems = [stems] if isinstance(stems, (str, pathlib.Path)) else list(stems)
        parts = [self._load(str(s), n_max) for s in stems]
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "has_hits"}
        self.has_hits = all(p["has_hits"] for p in parts)
        if active_only:
            keep = cat["in_active_volume"]
            cat = {k: v[keep] for k, v in cat.items()}
        for k, v in cat.items():
            setattr(self, k, v)
        self.stems, self.n_max, self.active_only = stems, n_max, active_only
        self.split = split_by_subrun(self.event_id[:, 0], self.event_id[:, 1], seed=split_seed)

    @staticmethod
    def _load(stem: str, n_max: int) -> dict:
        t = ak.from_parquet(stem + ".truth.parquet")
        r = ak.from_parquet(stem + ".reco.parquet")
        N = len(t)
        ev_index = _np(t["event_index"], np.int64)
        row = np.full(int(ev_index.max()) + 1 if N else 0, -1, np.int64); row[ev_index] = np.arange(N)
        d = {"event_id": _np(t["event_id"], np.int64).reshape(N, -1)[:, :3],
             "ctx": _np(t["nu_vtx"], np.float32).reshape(N, 3),
             "in_active_volume": _np(t["in_active_volume"], bool),
             "is_cc": _np(t["is_cc"], bool), "nu_pdg": _np(t["nu_pdg"], np.int64),
             "nu_energy": _np(t["nu_energy"], np.float32)}
        vtx_corr = _np(t["nu_vtx_corr"], np.float64).reshape(N, 3)
        # input set: the n_max most energetic primaries
        o = ak.argsort(t["prim_ke"], axis=1, ascending=False)
        d["n_prim"] = _np(t["n_prim"], np.int64)
        d["cls"] = _pad(t["prim_cls"][o], n_max, 0, np.int64)
        ke = _pad(t["prim_ke"][o], n_max, 0.0, np.float32)
        dirs = _pad(t["prim_dir"][o], n_max, 0.0, np.float32, inner=3)
        d["feat"] = np.concatenate([ke[..., None], dirs], -1)
        d["mask"] = np.arange(n_max)[None, :] < np.minimum(d["n_prim"], n_max)[:, None]
        # reco
        ri = row[_np(r["event_index"], np.int64)]
        d["has_slice"] = np.zeros(N, bool); d["has_slice"][ri] = True
        svtx = _np(r["slice_vtx"], np.float64).reshape(len(r), 3)
        d["matched"] = np.zeros(N, bool)
        d["matched"][ri] = np.linalg.norm(svtx - vtx_corr[ri], axis=1) < MATCH_CM
        d["is_nue_slice"] = np.zeros(N, bool); d["is_nue_slice"][ri] = _np(r["slice_pdg"]) == 12
        d["flash_found"] = np.zeros(N, bool); d["flash_found"][ri] = _np(r["flash_found"], bool)
        d["n_slices"] = np.zeros(N, np.int64); d["n_slices"][ri] = _np(r["n_slices"], np.int64)
        ev = np.full((N, len(EVENT_FIELDS)), np.nan, np.float32)
        ev[ri, 0:3] = svtx - d["ctx"][ri]
        ev[ri, 3] = _np(r["slice_nu_score"], np.float32)
        ev[ri, 4] = _np(r["slice_flashmatch_score"], np.float32)
        for j, k in ((5, "flash_totalpe"), (6, "flash_y_center"), (7, "flash_z_center"), (8, "flash_time")):
            ev[ri, j] = _np(r[k], np.float32)
        d["event"] = ev
        # PFParticles of the slice, in the reco file's order, the first N_PFP_MAX
        n_pfp = _np(r["n_pfp"], np.int64)
        d["n_pfp"] = np.zeros(N, np.int64); d["n_pfp"][ri] = n_pfp
        k = np.minimum(n_pfp, N_PFP_MAX)
        pf = np.full((len(r), N_PFP_MAX, len(PFP_FIELDS)), np.nan, np.float32)
        pm = np.arange(N_PFP_MAX)[None, :] < k[:, None]
        pf[..., 0] = np.where(pm, _pad(r["pfp_trkshr_score"], N_PFP_MAX, 0.0, np.float32), np.nan)
        pv = _pad(r["pfp_vtx"], N_PFP_MAX, 0.0, np.float32, inner=3)
        pf[..., 1:4] = np.where(pm[..., None], pv - svtx[:, None, :].astype(np.float32), np.nan)
        hits_path = pathlib.Path(stem + ".hits.parquet")
        d["has_hits"] = hits_path.exists()
        d["slice_nhits"] = np.zeros((N, N_PLANES), np.int64)
        d["slice_charge"] = np.zeros((N, N_PLANES), np.float32)
        if d["has_hits"]:
            h = ak.from_parquet(str(hits_path))
            hrow = row[_np(h["event_index"], np.int64)]
            rrow = {int(e): i for i, e in enumerate(_np(r["event_index"], np.int64))}
            hr = np.array([rrow[int(e)] for e in _np(h["event_index"], np.int64)], np.int64)
            d["slice_nhits"][hrow] = _np(h["slice_nhits"], np.int64).reshape(len(h), N_PLANES)
            d["slice_charge"][hrow] = _np(h["slice_charge"], np.float32).reshape(len(h), N_PLANES)
            for q, name in enumerate(("pfp_nhits", "pfp_charge", "pfp_dwire", "pfp_dtick")):
                a = _pad(h[name], N_PFP_MAX, 0.0, np.float32, inner=N_PLANES)
                for p in range(N_PLANES):
                    pf[hr, :, 4 + 4 * p + q] = np.where(pm[hr], a[:, :, p], np.nan)
        P = np.full((N, N_PFP_MAX, len(PFP_FIELDS)), np.nan, np.float32); P[ri] = pf
        d["pfp"] = P
        d["pfp_mask"] = np.isfinite(P[..., 0])
        return d

    def __len__(self):
        return len(self.ctx)

    def __getitem__(self, i):
        return {"cls": self.cls[i], "feat": self.feat[i], "mask": self.mask[i], "ctx": self.ctx[i],
                "event": self.event[i], "pfp": self.pfp[i], "pfp_mask": self.pfp_mask[i]}

    def summary(self) -> str:
        n = len(self); s = self.has_slice
        npf = np.bincount(np.clip(self.n_pfp[s], 0, N_PFP_MAX), minlength=N_PFP_MAX + 1)[1:]
        sp = np.bincount(self.split, minlength=3)
        lines = [f"EventDataset: {n} events from {len(self.stems)} file(s){' (active volume only)' if self.active_only else ''}",
                 f"  in active volume {self.in_active_volume.mean():.3f}; primaries per event p50 {np.median(self.n_prim):.0f}, "
                 f"p99 {np.percentile(self.n_prim, 99):.0f} (n_max {self.n_max})",
                 f"  neutrino slice {s.mean():.3f}; given a slice: matched {self.matched[s].mean() if s.any() else 0:.3f}, "
                 f"nu_e hypothesis {self.is_nue_slice[s].mean() if s.any() else 0:.3f}, flash {self.flash_found[s].mean() if s.any() else 0:.3f}",
                 f"  N_PFP 1..{N_PFP_MAX}: {(npf / max(1, npf.sum())).round(3).tolist()}",
                 f"  hit columns: {'yes' if self.has_hits else 'no'}; split train/val/test {sp[0]}/{sp[1]}/{sp[2]}"]
        return "\n".join(lines)
