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

Quantile columns. Some columns have a shape no fixed transform straightens: the flash time is a box (the beam spill,
3.6 to 5.2 us, with cliffs at both ends) plus a 2% tail of late flashes out to 20 us. A flow can only blur a cliff. Such
a column can be made a "quantile" column: its own empirical CDF (QUANTILE_K knots, fitted on training data) followed by
the inverse normal CDF, so the flow sees a standard normal and the cliffs and the tail are carried by the transform.
By default only the flash time is one; quantile_cols chooses others ("all" = every continuous column).

Exact values. The NTuples are full of values that are not measurements but bookkeeping: CosmicIP = 9999 when there is
no cosmic track, a contained fraction of exactly 0 or 1, the MCS fit's 15 GeV cap, an LLR of exactly 0 on a plane that
was not used, a shower energy of exactly 0. A flow can only land near such a value, never on it, and a classifier spots
"9998.7 instead of 9999" at once. So any exact value holding at least ATOM_MIN of a column's values (found at fit, at
most MAX_ATOMS per column) becomes an atom: its own flag, with the value written back exactly when the flag is set, and
noise in the value column underneath (the same flag-and-noise construction as below). The PFParticle score's exact 0
and 1 in the open-sample transform are the same idea.

PFParticle records carry two fit blocks (track and shower), each switched by its group flag (has_trk_fit, has_shr_fit).
A column inside a present block can still go missing (a failed dE/dx, a chi2 that never arrived), so any column missing
for more than VALID_MIN of the records that have its block earns its own validity flag. Whatever does not exist is
standard-normal noise in model space, and the flow learns that a low flag means "ignore the rest": the flag-and-noise
trick from XSuM-MINERvA, carried over.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

from .dataset import NT_EVENT_FIELDS, NT_PFP_FIELDS, VTX_COLS, WRONG_VTX_COLS, FLASH_COLS
from .geometry import ENCODED, TrackGeometry

CLIP = 8.0
VALID_MIN = 0.005
EPS_LOGIT = 1e-4
ATOM_MIN = 0.01      # an exact value holding at least this fraction of a column's values gets its own flag
ATOM_REL = 5e-4      # values this close (relative) count as the same atom: the MCS cap arrives as a little ladder,
ATOM_ABS = 1e-9      # 14.9994, 14.9984, ... 14.9964 GeV, the fit's last few iterations
MAX_ATOMS = 2
QUANTILE_K = 1024    # knots of a quantile column's CDF
QUANTILE_P = 1e-4    # its probabilities are kept inside [P, 1 - P], so the edges land at about +-3.7 sigma
DEFAULT_QUANTILE_EVENT = ("flash_time",)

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


def find_atoms(v, kind):
    """[(value, tolerance), ...]: the exact values of a column that hold at least ATOM_MIN of it. A column whose most
    common values form a grid (a quantised quantity such as a time in ticks) has no atoms: its spikes are the grid."""
    if kind in ("flag", "count"):
        return []
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    if len(v) < 100:
        return []
    u, c = np.unique(v.astype(np.float32).astype(np.float64), return_counts=True); f = c / len(v)
    atoms, grid = [], 0
    for i in np.argsort(-f):
        if f[i] < ATOM_MIN / 4:
            break
        if any(abs(u[i] - a) <= 2 * t for a, t in atoms):   # part of (or next to) an atom already found: atoms never overlap
            continue
        tol = max(ATOM_ABS, ATOM_REL * abs(u[i]))
        if len(atoms) < MAX_ATOMS and f[np.abs(u - u[i]) <= tol].sum() >= ATOM_MIN:
            atoms.append((float(u[i]), float(tol)))
        elif f[i] >= ATOM_MIN / 2:
            grid += 1
    return [] if grid > 4 else atoms


def _at(v, atom):
    a, t = atom
    return np.isfinite(v) & (np.abs(v - a) <= t)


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
        self.knots = None; self.probs = None   # quantile kind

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
        if k == "quantile":
            p = np.clip(np.interp(x, self.knots, self.probs), QUANTILE_P, 1 - QUANTILE_P)
            return ndtri(p)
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
        if k == "quantile":
            return np.interp(ndtr(np.asarray(u, np.float64)), self.probs, self.knots)
        return u

    def fit(self, x, rng):
        v = x[np.isfinite(x)]
        if self.kind == "log" and len(v):
            pos = v[v > 0]; self.eps = max(1e-6, 1e-3 * float(np.median(pos))) if len(pos) else 1e-3
        if self.kind == "asinh" and len(v):
            self.s0 = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 0.1)
        if self.kind == "quantile":
            q = np.linspace(0, 1, QUANTILE_K)
            k = np.quantile(v, q) if len(v) else np.array([0.0, 1.0])
            # tied knots (a quantised column) share one point at the middle of their probabilities
            self.knots, inv = np.unique(k, return_inverse=True)
            self.probs = np.bincount(inv, weights=q[:len(inv)] if len(v) else q[:2]) / np.bincount(inv)
            if len(self.knots) < 2:
                self.knots, self.probs = np.array([self.knots[0] - 0.5, self.knots[0] + 0.5]), np.array([0.0, 1.0])
        self.loc, self.scale = _robust(self.unscaled(v, rng))
        return self

    def forward(self, x, rng):
        z = (self.unscaled(x, rng) - self.loc) / self.scale
        return z if self.kind == "count" else np.clip(z, -CLIP, CLIP)

    def inverse(self, z):
        return self.raw(z * self.scale + self.loc)

    def state(self):
        s = [self.kind, self.eps, self.s0, self.loc, self.scale]
        return s + [{"knots": self.knots.tolist(), "probs": self.probs.tolist()}] if self.kind == "quantile" else s

    @classmethod
    def from_state(cls, s):
        c = cls(s[0]); c.eps, c.s0, c.loc, c.scale = (float(v) for v in s[1:5])
        if len(s) > 5:
            c.knots, c.probs = np.asarray(s[5]["knots"]), np.asarray(s[5]["probs"])
        return c


def _quantile_set(quantile, kinds):
    """The column names to make quantile columns: a list of names, "all" (every continuous column) or None."""
    if quantile in (None, "", "none"):
        return set()
    if quantile == "all":
        return {f for f, k in kinds.items() if k not in ("flag", "count")}
    names = set(quantile.split(",")) if isinstance(quantile, str) else set(quantile)
    unknown = names - set(kinds)
    if unknown:
        raise ValueError(f"unknown columns for quantile: {sorted(unknown)}")
    return {f for f in names if kinds[f] not in ("flag", "count")}


def design_mask(matched, flash_found) -> np.ndarray:
    """[n, 16]: the residual for a matched slice, the absolute vertex for a cosmic-dominated one, the flash columns with a flash."""
    matched = np.asarray(matched, bool); flash_found = np.asarray(flash_found, bool)
    m = np.ones((len(matched), len(NT_EVENT_FIELDS)), np.float32)
    m[:, VTX_COLS] = matched[:, None]; m[:, WRONG_VTX_COLS] = ~matched[:, None]; m[:, FLASH_COLS] = flash_found[:, None]
    return m


# event columns that never get atoms: the vertex and flash groups are switched on and off by design
_NO_ATOMS = set(VTX_COLS) | set(WRONG_VTX_COLS) | set(FLASH_COLS)


class NtEventTransform:
    """Same interface as xsum.data.transform.EventTransform: forward(y) -> (x, m), inverse(x, m), state/from_state.
    Model space is the 16 columns followed by one flag per atom (dim = 16 + number of atoms)."""
    names = NT_EVENT_FIELDS
    vtx_cols, wrong_cols, flash_cols = VTX_COLS, WRONG_VTX_COLS, FLASH_COLS
    clip = CLIP

    def __init__(self, quantile=DEFAULT_QUANTILE_EVENT):
        q = _quantile_set(quantile, EVENT_KINDS)
        self.cols = [_Columns("quantile" if f in q else EVENT_KINDS[f]) for f in NT_EVENT_FIELDS]
        self.atoms = []   # (column, value, tolerance)

    @property
    def dim(self):
        return len(NT_EVENT_FIELDS) + len(self.atoms)

    @property
    def model_names(self):
        return list(NT_EVENT_FIELDS) + [f"{NT_EVENT_FIELDS[j]}_is_{a:g}" for j, a, _ in self.atoms]

    def design_mask(self, matched, flash_found):
        """design_mask of the 16 columns, with the atom flags always on (they never sit in a switched group)."""
        m = design_mask(matched, flash_found)
        return np.concatenate([m, np.ones((len(m), len(self.atoms)), np.float32)], 1)

    def _hits(self, y):
        return [_at(y[:, j], (a, t)) for j, a, t in self.atoms]

    def fit(self, y, seed=0):
        y = np.asarray(y, np.float64); rng = np.random.default_rng(seed)
        self.atoms = [(j, a, t) for j, f in enumerate(NT_EVENT_FIELDS) if j not in _NO_ATOMS
                      for a, t in find_atoms(y[:, j], EVENT_KINDS[f])]
        at = np.zeros(y.shape, bool)
        for (j, _, _), h in zip(self.atoms, self._hits(y)):
            at[:, j] |= h
        for j, c in enumerate(self.cols):
            c.fit(np.where(at[:, j], np.nan, y[:, j]), rng)   # the continuous part only
        return self

    def forward(self, y, seed=0):
        y = np.asarray(y, np.float64); m = np.isfinite(y); rng = np.random.default_rng(seed)
        hits = self._hits(y); at = np.zeros(y.shape, bool)
        for (j, _, _), h in zip(self.atoms, hits):
            at[:, j] |= h
        x = np.stack([c.forward(np.where(m[:, j] & ~at[:, j], y[:, j], 0.0), rng) for j, c in enumerate(self.cols)], 1)
        x = np.where(at, rng.standard_normal(x.shape), x)                # under an atom: noise, not a value
        x = np.where(m & np.isfinite(x), x, 0.0)
        if self.atoms:
            xa = np.stack([np.where(m[:, j], _dequant(h, rng), 0.0) for (j, _, _), h in zip(self.atoms, hits)], 1)
            ma = np.stack([m[:, j] for j, _, _ in self.atoms], 1)
            x, m = np.concatenate([x, xa], 1), np.concatenate([m, ma], 1)
        return x.astype(np.float32), m.astype(np.float32)

    def inverse(self, x, m=None):
        x = np.asarray(x, np.float64); nb = len(NT_EVENT_FIELDS)
        y = np.stack([c.inverse(x[:, j]) for j, c in enumerate(self.cols)], 1)
        best = np.zeros_like(y)   # the strongest atom flag per column wins
        for k, (j, a, _) in enumerate(self.atoms):
            fl = x[:, nb + k]; on = (fl > 0) & (fl > best[:, j])
            y[on, j] = a; best[:, j] = np.where(on, fl, best[:, j])
        return y if m is None else np.where(np.asarray(m)[:, :nb] > 0, y, np.nan)

    def state(self):
        return {"cols": [c.state() for c in self.cols], "atoms": [list(a) for a in self.atoms]}

    @classmethod
    def from_state(cls, s):
        t = cls(); t.cols = [_Columns.from_state(c) for c in s["cols"]]
        t.atoms = [(int(j), float(a), float(tol)) for j, a, tol in s.get("atoms", [])]   # none before atoms existed
        return t


class NtPfpTransform:
    """The 59 raw PFParticle columns <-> model space (dim depends on which columns earn a validity flag or atoms at fit)."""

    def __init__(self, quantile=None, geometry=False):
        """geometry: generate the track geometry in wall coordinates (xsum.ntuple.geometry); every call then needs the
        reconstructed vertex of each row, vtx [n, 3]."""
        self.cols = {}; self.valid_flag = []; self.layout = []; self.atoms = {}   # column -> [(value, tolerance)]
        self.quantile = _quantile_set(quantile, PFP_KINDS)
        self.geometry = TrackGeometry() if geometry else None
        self.kinds = dict(PFP_KINDS, **(ENCODED if geometry else {}))

    def _encode(self, P, vtx):
        if self.geometry is None:
            return np.asarray(P, np.float64)
        if vtx is None:
            raise ValueError("this PFParticle transform works in wall coordinates: pass the reconstructed vertex, vtx")
        return self.geometry.encode(P, vtx)

    def _build_layout(self):
        self.layout = []   # (raw column, role) per model column; role "value", "valid" or ("atom", k)
        for j, f in enumerate(NT_PFP_FIELDS):
            self.layout.append((j, "value"))
            if j in self.valid_flag:
                self.layout.append((j, "valid"))
            for k in range(len(self.atoms.get(j, []))):
                self.layout.append((j, ("atom", k)))
        self.dim = len(self.layout)
        self.names = [NT_PFP_FIELDS[j] + ("" if r == "value" else "_valid" if r == "valid" else f"_is_{self.atoms[j][r[1]][0]:g}")
                      for j, r in self.layout]
        self.cont_cols = [i for i, (j, r) in enumerate(self.layout) if r == "value" and self.kinds[NT_PFP_FIELDS[j]] != "flag"]

    def _at_any(self, j, v):
        out = np.zeros(len(v), bool)
        for atom in self.atoms.get(j, []):
            out |= _at(v, atom)
        return out

    def _present(self, P):
        """Whether each record has the block of each column (the group flag)."""
        trk = P[:, _TRK] > 0.5; shr = P[:, _SHR] > 0.5
        return {None: np.ones(len(P), bool), "trk": trk, "shr": shr}

    def fit(self, P, seed=0, vtx=None):
        P = np.asarray(P, np.float64)
        if self.geometry is not None:
            self.geometry.fit(P, vtx)
        P = self._encode(P, vtx); rng = np.random.default_rng(seed); pres = self._present(P)
        self.valid_flag = []; self.atoms = {}
        for j, f in enumerate(NT_PFP_FIELDS):
            k = self.kinds[f]; inblock = pres[PFP_GROUP[j]]
            if k != "flag" and inblock.any() and np.isnan(P[inblock, j]).mean() > VALID_MIN:
                self.valid_flag.append(j)
            found = find_atoms(P[inblock, j], k)
            if found:
                self.atoms[j] = found
            self.cols[j] = _Columns("quantile" if f in self.quantile else k)   # kinds of the repurposed columns: geometry.ENCODED
            if k != "flag":
                v = P[inblock, j]
                self.cols[j].fit(np.where(self._at_any(j, v), np.nan, v), rng)   # the continuous part only
        self._build_layout()
        return self

    def forward(self, P, rng, vtx=None):
        P = self._encode(P, vtx); n = len(P); pres = self._present(P)
        x = rng.standard_normal((n, self.dim))
        for i, (j, role) in enumerate(self.layout):
            f = NT_PFP_FIELDS[j]; k = self.kinds[f]; v = P[:, j]
            ok = pres[PFP_GROUP[j]] & np.isfinite(v)
            if role == "valid":
                x[:, i] = _dequant(ok, rng); continue
            if isinstance(role, tuple):
                x[:, i] = _dequant(pres[PFP_GROUP[j]] & _at(v, self.atoms[j][role[1]]), rng); continue
            if k == "flag":
                x[:, i] = _dequant((v == 2) if f == "generation" else (v > 0.5), rng); continue
            ok &= ~self._at_any(j, v)   # an atom's value column stays noise
            x[ok, i] = self.cols[j].forward(v[ok], rng)
        return x.astype(np.float32)

    def inverse(self, x, vtx=None):
        x = np.asarray(x, np.float64); n = len(x)
        if self.geometry is not None and vtx is None:
            raise ValueError("this PFParticle transform works in wall coordinates: pass the reconstructed vertex, vtx")
        P = np.full((n, len(NT_PFP_FIELDS)), np.nan)
        valid = {j: np.ones(n, bool) for j in range(len(NT_PFP_FIELDS))}
        atom_flags = {}
        for i, (j, role) in enumerate(self.layout):
            if role == "valid":
                valid[j] = x[:, i] > 0
            elif isinstance(role, tuple):
                atom_flags.setdefault(j, []).append((self.atoms[j][role[1]][0], x[:, i]))
        for i, (j, role) in enumerate(self.layout):
            if role != "value":
                continue
            f = NT_PFP_FIELDS[j]
            if self.kinds[f] == "flag":
                P[:, j] = np.where(x[:, i] > 0, 2.0, 3.0) if f == "generation" else (x[:, i] > 0).astype(float)
            else:
                P[:, j] = np.where(valid[j], self.cols[j].inverse(x[:, i]), np.nan)
                best = np.zeros(n)
                for a, fl in atom_flags.get(j, []):   # the strongest atom flag wins, and its value is written exactly
                    on = (fl > 0) & (fl > best); P[on, j] = a; best = np.where(on, fl, best)
        pres = self._present(np.nan_to_num(P))
        for j in range(len(NT_PFP_FIELDS)):
            g = PFP_GROUP[j]
            if g is not None:
                P[~pres[g], j] = np.nan
        return P if self.geometry is None else self.geometry.decode(P, vtx)

    def state(self):
        return {"valid_flag": self.valid_flag, "cols": {str(j): c.state() for j, c in self.cols.items()},
                "atoms": {str(j): [list(a) for a in v] for j, v in self.atoms.items()},
                "geometry": None if self.geometry is None else self.geometry.state()}

    @classmethod
    def from_state(cls, s):
        geo = s.get("geometry")   # none before wall coordinates existed
        t = cls(geometry=geo is not None); t.valid_flag = list(s["valid_flag"])
        if geo is not None:
            t.geometry = TrackGeometry.from_state(geo)
        t.cols = {int(j): _Columns.from_state(c) for j, c in s["cols"].items()}
        t.atoms = {int(j): [tuple(map(float, a)) for a in v] for j, v in s.get("atoms", {}).items()}
        t._build_layout(); return t
