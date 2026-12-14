"""The PeLEE NTuples as event-level arrays the surrogate can train on.

Reads what scripts/curate/slim_ntuple.py writes (STEM.ntuple.parquet) and offers the same interface as
xsum.data.dataset.EventDataset, so the training code never has to ask which sample it is looking at:
  input     cls [N, n_max], feat [N, n_max, 4] = (kinetic energy GeV, unit direction), mask, ctx [N, 3] = true vertex,
            n_prim; from the generator's final-state particles mc_* (full momenta), neutrinos dropped, sorted by kinetic
            energy. tok_completeness / tok_purity [N, n_max]: how much of each particle Pandora reconstructed
  flags     has_slice (nslice == 1), matched (the slice is neutrino-dominated: nu_purity_from_pfp > MATCH_PURITY),
            is_nue_slice (slpdg 12), flash_found (a flash-match flash)
  event     [N, len(NT_EVENT_FIELDS)], NaN where a column does not exist
  pfp       [N, N_PFP_MAX, len(NT_PFP_FIELDS)]: every PFParticle of the slice, primaries first then by hit count;
            both the track-fit and the shower-fit block (Pandora fits every PFParticle both ways), with has_trk_fit and
            has_shr_fit columns; NaN beyond the event's PFParticles and where a fit failed
  pfp_truth [N, N_PFP_MAX, len(NT_PFP_TRUTH)]: the backtracked true particle of each PFParticle (diagnostics, not targets)
  split     [N] 0/1/2 by (run, subrun), as for the open sample; in_active_volume, is_cc, nu_pdg, nu_energy,
            interaction, event_id [N, 3]; weight_spline, weight_tune

A word on missing values, because the NTuples have several ways of saying "nothing here": -3.4e38 (float lowest),
+-inf, INT_MIN, -1 for a failed MCS or calorimetric fit, and the odd bit of out-of-range garbage in a few shower and
calorimetry branches. All of it becomes NaN. Two "nothing found" values do get to stay, because they mean something:
nu_flashmatch_score 9999 (no flash match) and CosmicIP 9999 (no cosmic track in the event).

shr_openangle_v sits this one out: in the trimmed Run 1 overlay NTuples it is either zero or anything up to 1e29, which
is many things but never an angle. (The converter gives swtrig the same treatment.)
"""
from __future__ import annotations

import pathlib

import awkward as ak
import numpy as np

from ..constants import pdg_class
from ..data.dataset import split_by_subrun
from ..prep.volumes import in_active_volume

N_PFP_MAX = 10
MATCH_PURITY = 0.5
NEUTRINOS = {12, -12, 14, -14, 16, -16}

# For a neutrino-dominated (matched) slice the vertex is stored as its residual to the true vertex. A cosmic-dominated
# slice has no business being compared with the neutrino, so it keeps its absolute position instead (the open-data
# version simply left that vertex undefined).
NT_EVENT_FIELDS = ["dvtx_x", "dvtx_y", "dvtx_z", "vtx_x", "vtx_y", "vtx_z", "topological_score", "nu_flashmatch_score",
                   "flash_pe", "flash_y", "flash_z", "flash_time", "cosmic_ip", "contained_fraction", "neutrino_energy",
                   "slice_calo_energy"]
VTX_COLS, WRONG_VTX_COLS, FLASH_COLS = [0, 1, 2], [3, 4, 5], [8, 9, 10, 11]

_PLANES = ("u", "v", "y")
# (field name, NTuple branch). Start points are relative to the reconstructed vertex; end points stay absolute
NT_PFP_COLUMNS = (
    [("generation", "pfp_generation_v"), ("trk_score", "trk_score_v"), ("pfpdg_track", "pfpdg"), ("nhits", "pfnhits"),
     ("nhits_u", "pfnplanehits_U"), ("nhits_v", "pfnplanehits_V"), ("nhits_y", "pfnplanehits_Y"),
     ("dx", "pfp_vtx_x_v"), ("dy", "pfp_vtx_y_v"), ("dz", "pfp_vtx_z_v"),
     ("has_trk_fit", None), ("trk_len", "trk_len_v"), ("trk_distance", "trk_distance_v"),
     ("trk_start_dx", "trk_sce_start_x_v"), ("trk_start_dy", "trk_sce_start_y_v"), ("trk_start_dz", "trk_sce_start_z_v"),
     ("trk_end_x", "trk_sce_end_x_v"), ("trk_end_y", "trk_sce_end_y_v"), ("trk_end_z", "trk_sce_end_z_v"),
     ("trk_dir_x", "trk_dir_x_v"), ("trk_dir_y", "trk_dir_y_v"), ("trk_dir_z", "trk_dir_z_v"),
     ("trk_range_muon_mom", "trk_range_muon_mom_v"), ("trk_mcs_muon_mom", "trk_mcs_muon_mom_v"),
     ("trk_energy_proton", "trk_energy_proton_v"), ("trk_energy_muon", "trk_energy_muon_v"),
     ("trk_llr_pid_score", "trk_llr_pid_score_v"), ("trk_pid_chipr", "trk_pid_chipr_v"), ("trk_pid_chimu", "trk_pid_chimu_v")]
    + [(f"trk_{q}_{p}", f"trk_{b}_{p}_v") for q, b in (("calo_energy", "calo_energy"), ("llr_pid", "llr_pid"),
                                                       ("trunk_dedx", "trunk_dEdx"), ("nhits", "nhits")) for p in _PLANES]
    + [("has_shr_fit", None)]
    + [(f"shr_energy_{p}", f"shr_energy_{p}_v") for p in _PLANES] + [(f"shr_dedx_{p}", f"shr_dedx_{p}_v") for p in _PLANES]
    + [("shr_start_dx", "shr_start_x_v"), ("shr_start_dy", "shr_start_y_v"), ("shr_start_dz", "shr_start_z_v"),
       ("shr_dist", "shr_dist_v"), ("shr_theta", "shr_theta_v"), ("shr_phi", "shr_phi_v")]
    + [(f"shr_tkfit_dedx_{p}", f"shr_tkfit_dedx_{p}_v") for p in _PLANES]
    + [("shr_llr_pid_score", "shr_llr_pid_score_v"), ("shr_moliere_avg", "shr_moliere_avg_v")])
NT_PFP_FIELDS = [f for f, _ in NT_PFP_COLUMNS]
NT_PFP_TRUTH = ["pdg", "energy", "px", "py", "pz", "purity", "completeness", "overlay_purity", "start_x", "start_y", "start_z"]
_TRUTH_BRANCHES = ["backtracked_pdg", "backtracked_e", "backtracked_px", "backtracked_py", "backtracked_pz",
                   "backtracked_purity", "backtracked_completeness", "backtracked_overlay_purity",
                   "backtracked_start_x", "backtracked_start_y", "backtracked_start_z"]
_RELATIVE = {"dx": 0, "dy": 1, "dz": 2, "trk_start_dx": 0, "trk_start_dy": 1, "trk_start_dz": 2,
             "shr_start_dx": 0, "shr_start_dy": 1, "shr_start_dz": 2}
# physical ranges: anything outside is a failed fit, or garbage that happens to look like a number
_VALID = {"trk_score": (0, 1), "trk_mcs_muon_mom": (0, 50), "trk_range_muon_mom": (0, 50), "trk_pid_chipr": (0, 1e5),
          "trk_pid_chimu": (0, 1e5), "shr_theta": (0, np.pi), "shr_phi": (-np.pi, np.pi),
          **{f"trk_calo_energy_{p}": (0, 1e5) for p in _PLANES}, **{f"trk_nhits_{p}": (0, 1e5) for p in _PLANES}}


def clean(x) -> np.ndarray:
    """Float array with every NTuple missing-value marker as NaN: float lowest/highest, +-inf, INT_MIN."""
    x = np.asarray(x, np.float64)
    return np.where(np.isfinite(x) & (np.abs(x) < 1e30) & (x != -2147483648), x, np.nan)


def _dense(jagged, n, inner=None):
    """Jagged per-event lists -> [N, n] float64 (NaN-padded), keeping the first n entries."""
    N = len(jagged)
    counts = np.asarray(ak.to_numpy(ak.num(jagged, axis=1)), np.int64)
    flat = np.asarray(ak.to_numpy(ak.flatten(jagged, axis=1)), np.float64)
    out = np.full((N, n), np.nan)
    if len(flat):
        rows = np.repeat(np.arange(N), counts)
        pos = np.arange(len(flat)) - np.repeat(np.cumsum(counts) - counts, counts)
        keep = pos < n
        out[rows[keep], pos[keep]] = flat[keep]
    return out


class NTupleDataset:
    def __init__(self, stems, active_only: bool = False, n_max: int = 64, split_seed: int = 0, n_events=None):
        stems = [stems] if isinstance(stems, (str, pathlib.Path)) else list(stems)
        parts = [self._load(str(s), n_max, n_events) for s in stems]
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if active_only:
            cat = {k: v[cat["in_active_volume"]] for k, v in cat.items()}
        for k, v in cat.items():
            setattr(self, k, v)
        self.stems, self.n_max, self.active_only, self.has_hits = stems, n_max, active_only, True
        self.split = split_by_subrun(self.event_id[:, 0], self.event_id[:, 1], seed=split_seed)

    @staticmethod
    def _load(stem: str, n_max: int, n_events=None) -> dict:
        a = ak.from_parquet(stem + ".ntuple.parquet")
        if n_events is not None:
            a = a[:n_events]
        N = len(a); g = lambda k: ak.to_numpy(a[k])
        d = {"event_id": np.stack([g("run"), g("sub"), g("evt")], 1).astype(np.int64),
             "nu_pdg": g("nu_pdg").astype(np.int64), "is_cc": g("ccnc") == 0, "interaction": g("interaction").astype(np.int64),
             "nu_energy": clean(g("nu_e")).astype(np.float32),
             "weight_spline": clean(g("weightSpline")).astype(np.float32), "weight_tune": clean(g("weightTune")).astype(np.float32)}
        vt = np.stack([clean(g(f"true_nu_vtx_{c}")) for c in "xyz"], 1)
        d["ctx"] = vt.astype(np.float32)
        d["in_active_volume"] = in_active_volume(vt)
        # input set: the generator's final-state particles minus the neutrinos, most energetic first, n_max of them
        pdg = a["mc_pdg"]; keep = ~(abs(pdg) == 12) & ~(abs(pdg) == 14) & ~(abs(pdg) == 16)
        mc = {k: a[k][keep] for k in ("mc_pdg", "mc_E", "mc_px", "mc_py", "mc_pz", "mc_completeness", "mc_purity")}
        p2 = mc["mc_px"] ** 2 + mc["mc_py"] ** 2 + mc["mc_pz"] ** 2
        m = np.sqrt(np.maximum(mc["mc_E"] ** 2 - p2, 0)); ke = mc["mc_E"] - m
        o = ak.argsort(ke, axis=1, ascending=False)
        d["n_prim"] = np.asarray(ak.to_numpy(ak.num(ke, axis=1)), np.int64)
        pd = _dense(mc["mc_pdg"][o], n_max)
        d["mask"] = np.isfinite(pd)
        d["cls"] = np.where(d["mask"], pdg_class(np.nan_to_num(pd).ravel().astype(np.int64)).reshape(pd.shape), 0).astype(np.int64)
        pn = np.sqrt(_dense(p2[o], n_max)); pn[pn == 0] = 1.0
        dirs = np.stack([_dense(mc[k][o], n_max) for k in ("mc_px", "mc_py", "mc_pz")], -1) / pn[..., None]
        d["feat"] = np.nan_to_num(np.concatenate([_dense(ke[o], n_max)[..., None], dirs], -1)).astype(np.float32)
        from .geometry import token_physics   # here, not at the top: geometry reads this module's field lists
        d["tok_physics"] = token_physics(d["cls"], d["feat"], vt, d["mask"])
        d["tok_completeness"] = _dense(mc["mc_completeness"][o], n_max).astype(np.float32)
        d["tok_purity"] = _dense(mc["mc_purity"][o], n_max).astype(np.float32)
        # flags
        has = g("nslice") == 1
        d["has_slice"] = has
        d["matched"] = has & (np.nan_to_num(clean(g("nu_purity_from_pfp"))) > MATCH_PURITY)
        d["is_nue_slice"] = has & (g("slpdg") == 12)
        fpe = clean(g("flash_pe"))
        d["flash_found"] = has & np.isfinite(fpe) & (fpe > 0)
        d["slice_purity"] = np.where(has, clean(g("nu_purity_from_pfp")), np.nan).astype(np.float32)
        d["slice_completeness"] = np.where(has, clean(g("nu_completeness_from_pfp")), np.nan).astype(np.float32)
        # event vector, only for events with a slice
        vr = np.stack([clean(g(f"reco_nu_vtx_sce_{c}")) for c in "xyz"], 1)
        ev = np.full((N, len(NT_EVENT_FIELDS)), np.nan)
        # mind the frames: the _sce reco vertex is already corrected back to true coordinates, so it pairs with
        # true_nu_vtx, not true_nu_vtx_sce (the wrong pairing quietly triples the residual)
        ev[:, 0:3] = np.where(d["matched"][:, None], vr - vt, np.nan)
        ev[:, 3:6] = np.where(d["matched"][:, None], np.nan, vr)
        for j, b in ((6, "topological_score"), (7, "nu_flashmatch_score"), (8, "flash_pe"), (9, "flash_y"), (10, "flash_z"),
                     (11, "flash_time"), (12, "CosmicIP"), (13, "contained_fraction"), (14, "NeutrinoEnergy2"), (15, "SliceCaloEnergy2")):
            ev[:, j] = clean(g(b))
        ev[:, FLASH_COLS] = np.where(d["flash_found"][:, None], ev[:, FLASH_COLS], np.nan)
        ev[~has] = np.nan
        d["event"] = ev.astype(np.float32)
        d["reco_vtx"] = np.where(has[:, None], vr, np.nan).astype(np.float32)
        # PFParticles: primaries first, then the busiest by hit count; the first N_PFP_MAX make the cut
        order = ak.argsort(a["pfp_generation_v"] * 100000 - a["pfnhits"], axis=1, stable=True)
        d["n_pfp"] = np.where(has, g("n_pfps"), 0).astype(np.int64)
        P = np.full((N, N_PFP_MAX, len(NT_PFP_FIELDS)), np.nan)
        for j, (f, b) in enumerate(NT_PFP_COLUMNS):
            if b is None:
                continue
            v = clean(_dense(a[b][order], N_PFP_MAX))
            if f == "pfpdg_track":
                v = np.where(np.isfinite(v), (v == 13).astype(float), np.nan)
            if f in _RELATIVE:
                v = v - vr[:, None, _RELATIVE[f]]
            if f in _VALID:
                lo, hi = _VALID[f]; v = np.where((v >= lo) & (v <= hi), v, np.nan)
            P[..., j] = v
        exists = np.isfinite(P[..., NT_PFP_FIELDS.index("nhits")])
        trk = exists & np.isfinite(P[..., NT_PFP_FIELDS.index("trk_len")])
        shr = exists & np.isfinite(P[..., NT_PFP_FIELDS.index("shr_energy_y")])
        P[..., NT_PFP_FIELDS.index("has_trk_fit")] = np.where(exists, trk, np.nan)
        P[..., NT_PFP_FIELDS.index("has_shr_fit")] = np.where(exists, shr, np.nan)
        P[~has] = np.nan
        d["pfp"] = P.astype(np.float32)
        d["pfp_mask"] = np.isfinite(P[..., NT_PFP_FIELDS.index("nhits")])
        T = np.stack([clean(_dense(a[b][order], N_PFP_MAX)) for b in _TRUTH_BRANCHES], -1)
        T[~d["pfp_mask"]] = np.nan
        d["pfp_truth"] = T.astype(np.float32)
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
        pm = self.pfp_mask
        f = lambda name: float(np.nanmean(self.pfp[..., NT_PFP_FIELDS.index(name)][pm])) if pm.any() else 0.0
        return "\n".join([
            f"NTupleDataset: {n} events from {len(self.stems)} file(s){' (active volume only)' if self.active_only else ''}",
            f"  in active volume {self.in_active_volume.mean():.3f}; CC {self.is_cc.mean():.3f}; final-state particles per "
            f"event p50 {np.median(self.n_prim):.0f}, p99 {np.percentile(self.n_prim, 99):.0f} (n_max {self.n_max})",
            f"  neutrino slice {s.mean():.3f}; given a slice: matched {self.matched[s].mean() if s.any() else 0:.3f}, "
            f"nu_e hypothesis {self.is_nue_slice[s].mean() if s.any() else 0:.3f}, flash {self.flash_found[s].mean() if s.any() else 0:.3f}",
            f"  N_PFP 1..{N_PFP_MAX}: {(npf / max(1, npf.sum())).round(3).tolist()} (truncated above {N_PFP_MAX}: "
            f"{(self.n_pfp[s] > N_PFP_MAX).mean() if s.any() else 0:.4f})",
            f"  PFParticles: track fit {f('has_trk_fit'):.3f}, shower fit {f('has_shr_fit'):.3f}; split train/val/test {sp[0]}/{sp[1]}/{sp[2]}"])
