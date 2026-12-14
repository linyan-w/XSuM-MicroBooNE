"""Getting the NTuple event vector and PFParticle records into a space a flow can be happy in.

Each raw column has a kind:
  flag    a 0/1 quantity, dequantised into [-1, -0.2) or (0.2, 1] (decodes by sign)
  count   a non-negative integer, log(n + 1 + u) with a uniform offset u (decodes exactly by flooring); never clipped
  log     a positive quantity, log(x + eps)
  logit   a quantity in [0, 1], logit with the edges clipped
  asinh   a signed offset with a millimetre core and long tails, asinh(x / s0)
  lin     everything else (positions, direction cosines, PID scores in [-1, 1], angles)
followed by robust standardisation (median, 1.4826 MAD floored at half the standard deviation) and a clip at +-8, so
no single outlier gets to drag the scale around.

PFParticle records carry two fit blocks (track and shower), each switched by its group flag (has_trk_fit, has_shr_fit).
A column inside a present block can still go missing (a failed dE/dx, a chi2 that never arrived), so any column missing
for more than VALID_MIN of the records that have its block earns its own validity flag. Whatever does not exist is
standard-normal noise in model space, and the flow learns that a low flag means "ignore the rest": the flag-and-noise
trick from XSuM-MINERvA, carried over.
"""
from __future__ import annotations

import numpy as np

from .dataset import NT_EVENT_FIELDS, NT_PFP_FIELDS, VTX_COLS, WRONG_VTX_COLS, FLASH_COLS

CLIP = 8.0
VALID_MIN = 0.005
EPS_LOGIT = 1e-4

EVENT_KINDS = {"dvtx_x": "asinh", "dvtx_y": "asinh", "dvtx_z": "asinh", "vtx_x": "lin", "vtx_y": "lin", "vtx_z": "lin",
               "topological_score": "logit", "nu_flashmatch_score": "log", "flash_pe": "log", "flash_y": "lin",
               "flash_z": "lin", "flash_time": "log", "cosmic_ip": "log", "contained_fraction": "logit",
               "neutrino_energy": "log", "slice_calo_energy": "log"}


def _pfp_kind(f):
    if f in ("generation", "pfpdg_track", "has_trk_fit", "has_shr_fit"):
        return "flag"
    if f in ("nhits", "nhits_u", "nhits_v", "nhits_y") or f.startswith("trk_nhits_"):
        return "count"
    if f == "trk_score":
        return "logit"
    if f in ("dx", "dy", "dz") or "start_d" in f or f in ("trk_llr_pid_u", "trk_llr_pid_v", "trk_llr_pid_y"):
        return "asinh"   # signed with long tails (the per-plane LLRs happily reach the thousands)
    if f.startswith(("trk_end_", "trk_dir_", "trk_llr_pid_score", "shr_llr_pid", "shr_theta", "shr_phi")):
        return "lin"
    return "log"


PFP_KINDS = {f: _pfp_kind(f) for f in NT_PFP_FIELDS}
_TRK = NT_PFP_FIELDS.index("has_trk_fit"); _SHR = NT_PFP_FIELDS.index("has_shr_fit")
PFP_GROUP = {j: ("trk" if _TRK < j < _SHR else "shr" if j > _SHR else None) for j in range(len(NT_PFP_FIELDS))}


def _dequant(flag, rng):
    u = 0.2 + 0.8 * rng.random(np.shape(flag))
    return np.where(flag, u, -u)


def _robust(v):
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0, 1.0
    loc = float(np.median(v)); sc = max(1.4826 * float(np.median(np.abs(v - loc))), 0.5 * float(np.std(v)))
    return loc, (sc if sc > 1e-9 else 1.0)


class _Columns:
    """Forward/inverse of one column of a given kind, with its own constants."""

    def __init__(self, kind):
        self.kind = kind; self.eps = 1.0; self.s0 = 1.0; self.loc = 0.0; self.scale = 1.0

    def unscaled(self, x, rng):
        k = self.kind
        if k == "count":
            return np.log(np.clip(x, 0, None) + 1 + 0.05 + 0.9 * rng.random(np.shape(x)))
        if k == "log":
            return np.log(np.clip(x, 0, None) + self.eps)
        if k == "logit":
            p = np.clip(x, EPS_LOGIT, 1 - EPS_LOGIT); return np.log(p / (1 - p))
        if k == "asinh":
            return np.arcsinh(x / self.s0)
        return np.asarray(x, np.float64)

    def raw(self, u):
        k = self.kind
        if k == "count":
            return np.maximum(0.0, np.floor(np.exp(np.clip(u, -30, 30))) - 1)
        if k == "log":
            return np.maximum(0.0, np.exp(np.clip(u, -30, 30)) - self.eps)
        if k == "logit":
            return 1.0 / (1.0 + np.exp(-np.clip(u, -40, 40)))
        if k == "asinh":
            return np.sinh(u) * self.s0
        return u

    def fit(self, x, rng):
        v = x[np.isfinite(x)]
        if self.kind == "log" and len(v):
            pos = v[v > 0]; self.eps = max(1e-6, 1e-3 * float(np.median(pos))) if len(pos) else 1e-3
        if self.kind == "asinh" and len(v):
            self.s0 = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 0.1)
        self.loc, self.scale = _robust(self.unscaled(v, rng))
        return self

    def forward(self, x, rng):
        z = (self.unscaled(x, rng) - self.loc) / self.scale
        return z if self.kind == "count" else np.clip(z, -CLIP, CLIP)

    def inverse(self, z):
        return self.raw(z * self.scale + self.loc)

    def state(self):
        return [self.kind, self.eps, self.s0, self.loc, self.scale]

    @classmethod
    def from_state(cls, s):
        c = cls(s[0]); c.eps, c.s0, c.loc, c.scale = (float(v) for v in s[1:]); return c


def design_mask(matched, flash_found) -> np.ndarray:
    """[n, 16]: the residual for a matched slice, the absolute vertex for a cosmic-dominated one, the flash columns with a flash."""
    matched = np.asarray(matched, bool); flash_found = np.asarray(flash_found, bool)
    m = np.ones((len(matched), len(NT_EVENT_FIELDS)), np.float32)
    m[:, VTX_COLS] = matched[:, None]; m[:, WRONG_VTX_COLS] = ~matched[:, None]; m[:, FLASH_COLS] = flash_found[:, None]
    return m


class NtEventTransform:
    """Same interface as xsum.data.transform.EventTransform: forward(y) -> (x, m), inverse(x, m), state/from_state."""
    names = NT_EVENT_FIELDS
    design_mask = staticmethod(design_mask)
    vtx_cols, wrong_cols, flash_cols = VTX_COLS, WRONG_VTX_COLS, FLASH_COLS
    dim = len(NT_EVENT_FIELDS)
    clip = CLIP

    def __init__(self):
        self.cols = [_Columns(EVENT_KINDS[f]) for f in NT_EVENT_FIELDS]

    def fit(self, y, seed=0):
        rng = np.random.default_rng(seed)
        for j, c in enumerate(self.cols):
            c.fit(np.asarray(y[:, j], np.float64), rng)
        return self

    def forward(self, y, seed=0):
        y = np.asarray(y, np.float64); m = np.isfinite(y); rng = np.random.default_rng(seed)
        x = np.stack([c.forward(np.where(m[:, j], y[:, j], 0.0), rng) for j, c in enumerate(self.cols)], 1)
        return np.where(m & np.isfinite(x), x, 0.0).astype(np.float32), m.astype(np.float32)

    def inverse(self, x, m=None):
        x = np.asarray(x, np.float64)
        y = np.stack([c.inverse(x[:, j]) for j, c in enumerate(self.cols)], 1)
        return y if m is None else np.where(np.asarray(m) > 0, y, np.nan)

    def state(self):
        return {"cols": [c.state() for c in self.cols]}

    @classmethod
    def from_state(cls, s):
        t = cls(); t.cols = [_Columns.from_state(c) for c in s["cols"]]; return t


class NtPfpTransform:
    """The 59 raw PFParticle columns <-> model space (dim depends on which columns earn a validity flag at fit)."""

    def __init__(self):
        self.cols = {}; self.valid_flag = []; self.layout = []

    def _build_layout(self):
        self.layout = []   # (raw column, role) per model column; role "value" or "valid"
        for j, f in enumerate(NT_PFP_FIELDS):
            self.layout.append((j, "value"))
            if j in self.valid_flag:
                self.layout.append((j, "valid"))
        self.dim = len(self.layout)
        self.names = [NT_PFP_FIELDS[j] + ("" if r == "value" else "_valid") for j, r in self.layout]
        self.cont_cols = [i for i, (j, r) in enumerate(self.layout) if r == "value" and PFP_KINDS[NT_PFP_FIELDS[j]] != "flag"]

    def _present(self, P):
        """Whether each record has the block of each column (the group flag)."""
        trk = P[:, _TRK] > 0.5; shr = P[:, _SHR] > 0.5
        return {None: np.ones(len(P), bool), "trk": trk, "shr": shr}

    def fit(self, P, seed=0):
        P = np.asarray(P, np.float64); rng = np.random.default_rng(seed); pres = self._present(P)
        self.valid_flag = []
        for j, f in enumerate(NT_PFP_FIELDS):
            k = PFP_KINDS[f]; inblock = pres[PFP_GROUP[j]]
            if k != "flag" and inblock.any() and np.isnan(P[inblock, j]).mean() > VALID_MIN:
                self.valid_flag.append(j)
            self.cols[j] = _Columns(k)
            if k != "flag":
                self.cols[j].fit(P[inblock, j], rng)
        self._build_layout()
        return self

    def forward(self, P, rng):
        P = np.asarray(P, np.float64); n = len(P); pres = self._present(P)
        x = rng.standard_normal((n, self.dim))
        for i, (j, role) in enumerate(self.layout):
            f = NT_PFP_FIELDS[j]; k = PFP_KINDS[f]; v = P[:, j]
            ok = pres[PFP_GROUP[j]] & np.isfinite(v)
            if role == "valid":
                x[:, i] = _dequant(ok, rng); continue
            if k == "flag":
                x[:, i] = _dequant((v == 2) if f == "generation" else (v > 0.5), rng); continue
            x[ok, i] = self.cols[j].forward(v[ok], rng)
        return x.astype(np.float32)

    def inverse(self, x):
        x = np.asarray(x, np.float64); n = len(x)
        P = np.full((n, len(NT_PFP_FIELDS)), np.nan)
        valid = {j: np.ones(n, bool) for j in range(len(NT_PFP_FIELDS))}
        for i, (j, role) in enumerate(self.layout):
            if role == "valid":
                valid[j] = x[:, i] > 0
        for i, (j, role) in enumerate(self.layout):
            if role != "value":
                continue
            f = NT_PFP_FIELDS[j]
            if PFP_KINDS[f] == "flag":
                P[:, j] = np.where(x[:, i] > 0, 2.0, 3.0) if f == "generation" else (x[:, i] > 0).astype(float)
            else:
                P[:, j] = np.where(valid[j], self.cols[j].inverse(x[:, i]), np.nan)
        pres = self._present(np.nan_to_num(P))
        for j in range(len(NT_PFP_FIELDS)):
            g = PFP_GROUP[j]
            if g is not None:
                P[~pres[g], j] = np.nan
        return P

    def state(self):
        return {"valid_flag": self.valid_flag, "cols": {str(j): c.state() for j, c in self.cols.items()}}

    @classmethod
    def from_state(cls, s):
        t = cls(); t.valid_flag = list(s["valid_flag"])
        t.cols = {int(j): _Columns.from_state(c) for j, c in s["cols"].items()}
        t._build_layout(); return t
