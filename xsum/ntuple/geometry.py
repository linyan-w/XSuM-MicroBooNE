"""The detector's shape, made explicit: where a straight line hits the wall, how far a charged particle gets before it
stops, and the two uses the surrogate makes of them.

A track in MicroBooNE ends where the particle stops (its range) or where it leaves the detector, whichever comes first.
A flow asked to draw track lengths and end points from scratch has to learn that min() and the box it lives in, and the
first full NTuple training didn't: its tracks came out too short, ended just inside the wall instead of on it, and the
range momentum of a contained muon fell to 60% of the truth at 1 GeV. So, on both sides of the model:

  truth   each true particle carries its expected range, its distance to the wall along its direction from the true
          vertex, the smaller of the two, and whether it should stop inside (token_physics). The encoder no longer has
          to discover the box from the vertex coordinates.

  reco    a track's geometry is generated in coordinates where the wall is a number, not a surface (TrackGeometry):

            trk_end_x  ->  f, the chord (start to end) as a fraction of the distance to the wall along it.
                           A track that leaves the detector has f = 1, whatever its start and direction.
            trk_end_y,z ->  the chord's direction relative to trk_dir (gnomonic coordinates in the plane across it)
            trk_len    ->  log(length / chord), the little bit a scattered track gains over a straight line
            trk_range_muon_mom, trk_energy_proton  ->  log residuals from tables in trk_len fitted to the training
                           sample: both are functions of the length in the NTuple, so they now agree with it

          and decoded back exactly (end = start + f x wall distance x chord direction, and so on), so the NTuple a user
          gets has the usual columns, and an exiting track ends on the wall by construction.

The distance to the wall is floored at WALL_FLOOR (30 cm) wherever it is a denominator. Without the floor, a track
whose start point lands on the edge of the box pointing outwards sees a wall at ~0 cm, and "a fraction of the distance
to the wall" collapses the track to nothing: the first full run in these coordinates made 2.3x too many ~1 cm tracks
that way. Under 10% of real tracks start that close to a wall, and for them f simply becomes chord / 30 cm.

The box is the active volume as the NTuple's space-charge-corrected end points see it; the ranges are fits of
log(range / cm) in kinetic energy to the NTuples' own range-based columns (residuals below 1%), a pion taking the muon's
scaled by mass.
"""
from __future__ import annotations

import numpy as np

from ..constants import PDG_CLASS
from .dataset import NT_PFP_FIELDS

BOX_LO = np.array([-1.55, -115.53, 0.1])     # cm
BOX_HI = np.array([254.8, 117.47, 1036.9])
M_MU, M_PI = 0.1056584, 0.1395704
_MU_RANGE = np.array([2.7e-04, -1.0558e-01, 9.1412e-01, 6.07568])     # log(R/cm) = poly3(log(T/GeV))
_P_RANGE = np.array([-2.399e-02, -1.6045e-01, 1.36905, 5.76587])
_MU, _MUB, _P, _PIP, _PIM = PDG_CLASS[13], PDG_CLASS[-13], PDG_CLASS[2212], PDG_CLASS[211], PDG_CLASS[-211]
N_TOKEN_PHYSICS = 4
TABLE_K = 256
WALL_FLOOR = 30.0   # cm; see above

_I = {f: NT_PFP_FIELDS.index(f) for f in NT_PFP_FIELDS}
START = [_I[f"trk_start_d{a}"] for a in "xyz"]
END = [_I[f"trk_end_{a}"] for a in "xyz"]
DIR = [_I[f"trk_dir_{a}"] for a in "xyz"]
LEN, RANGE_MU, RANGE_P = _I["trk_len"], _I["trk_range_muon_mom"], _I["trk_energy_proton"]
# what each repurposed column holds in model space, and the kind it is transformed with
ENCODED = {"trk_end_x": "quantile", "trk_end_y": "asinh", "trk_end_z": "asinh", "trk_len": "quantile",
           "trk_range_muon_mom": "quantile", "trk_energy_proton": "quantile"}


def wall_distance(start, direction):
    """Distance (cm) from start (pulled into the box) along the unit vector `direction` to the box wall."""
    s = np.clip(np.asarray(start, np.float64), BOX_LO, BOX_HI); d = np.asarray(direction, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (BOX_HI - s) / d, np.where(d < 0, (BOX_LO - s) / d, np.inf))
    w = np.min(t, -1)
    return np.where(np.isfinite(w), w, np.nan)


def csda_range(cls, T):
    """Expected range (cm) of a charged particle of class `cls` and kinetic energy T (GeV); 0 for anything else."""
    T = np.clip(np.asarray(T, np.float64), 1e-4, None); lt = np.log(T); R = np.zeros(np.shape(T))
    mu = (cls == _MU) | (cls == _MUB); p = cls == _P; pi = (cls == _PIP) | (cls == _PIM)
    R = np.where(mu, np.exp(np.polyval(_MU_RANGE, lt)), R)
    R = np.where(p, np.exp(np.polyval(_P_RANGE, lt)), R)
    R = np.where(pi, (M_PI / M_MU) * np.exp(np.polyval(_MU_RANGE, lt + np.log(M_MU / M_PI))), R)
    return R


def token_physics(cls, feat, vertex, mask):
    """[N, n, 4] per true particle: log1p(range), log1p(distance to the wall from the true vertex along its direction),
    log1p(the smaller), and 1 if it should stop inside. Zero for padding; a vertex outside the box sees a wall at 0."""
    R = csda_range(cls, feat[..., 0])
    v = np.asarray(vertex, np.float64)[:, None, :]
    inside = np.all((v >= BOX_LO) & (v <= BOX_HI), -1)
    W = np.where(inside, np.nan_to_num(wall_distance(v, feat[..., 1:4]), nan=0.0), 0.0)
    out = np.stack([np.log1p(R), np.log1p(W), np.log1p(np.minimum(R, W)), (R > 0) & (R < W)], -1)
    return np.where(mask[..., None], out, 0.0).astype(np.float32)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def _frame(d):
    """Two unit vectors across d, chosen from d alone (so encode and decode agree)."""
    a = np.where(np.abs(d[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = _unit(np.cross(d, a)); e2 = np.cross(d, e1)
    return e1, e2


def _table(x, y, k=TABLE_K):
    """Median of y in k quantile bins of x: a monotone-enough lookup for a quantity that is a function of x."""
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    q = np.unique(np.quantile(x, np.linspace(0, 1, k + 1)))
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    xs = np.array([np.median(x[b == i]) for i in range(len(q) - 1) if (b == i).any()])
    ys = np.array([np.median(y[b == i]) for i in range(len(q) - 1) if (b == i).any()])
    return xs.tolist(), ys.tolist()


class TrackGeometry:
    """Raw PFParticle rows (with the reconstructed vertex of each) <-> the same rows with the track geometry in the
    coordinates described above. Columns other than the six repurposed ones pass through untouched."""

    def __init__(self, floor=WALL_FLOOR):
        self.tab_mu = None; self.tab_p = None; self.floor = float(floor)

    def fit(self, P, vtx):
        P = np.asarray(P, np.float64); lx = np.log(P[:, LEN])
        with np.errstate(invalid="ignore", divide="ignore"):
            self.tab_mu = _table(lx, np.log(P[:, RANGE_MU])); self.tab_p = _table(lx, np.log(P[:, RANGE_P]))
        return self

    def encode(self, P, vtx):
        P = np.array(P, np.float64); s = np.asarray(vtx, np.float64) + P[:, START]
        d = _unit(P[:, DIR]); ch = P[:, END] - s; C = np.linalg.norm(ch, axis=1)
        u = ch / np.maximum(C, 1e-6)[:, None]
        e1, e2 = _frame(d); ud = np.maximum((u * d).sum(1), 0.05)   # a chord pointing backwards is folded in
        lx = np.log(P[:, LEN])
        with np.errstate(invalid="ignore", divide="ignore"):
            P[:, END[0]] = C / np.maximum(wall_distance(s, u), self.floor)
            P[:, END[1]] = (u * e1).sum(1) / ud
            P[:, END[2]] = (u * e2).sum(1) / ud
            P[:, LEN] = np.maximum(np.log(P[:, LEN] / np.maximum(C, 1e-6)), 0.0)
            P[:, RANGE_MU] = np.log(P[:, RANGE_MU]) - np.interp(lx, *self.tab_mu)
            P[:, RANGE_P] = np.log(P[:, RANGE_P]) - np.interp(lx, *self.tab_p)
        return P

    def decode(self, P, vtx):
        P = np.array(P, np.float64); s = np.asarray(vtx, np.float64) + P[:, START]
        d = _unit(P[:, DIR]); e1, e2 = _frame(d)
        u = _unit(d + P[:, END[1], None] * e1 + P[:, END[2], None] * e2)
        C = P[:, END[0]] * np.maximum(wall_distance(s, u), self.floor)
        L = C * np.exp(P[:, LEN]); lx = np.log(L)
        P[:, END] = s + C[:, None] * u
        P[:, LEN] = L
        with np.errstate(invalid="ignore", divide="ignore"):
            P[:, RANGE_MU] = np.exp(np.interp(lx, *self.tab_mu) + P[:, RANGE_MU])
            P[:, RANGE_P] = np.exp(np.interp(lx, *self.tab_p) + P[:, RANGE_P])
        return P

    def state(self):
        return {"tab_mu": self.tab_mu, "tab_p": self.tab_p, "floor": self.floor}

    @classmethod
    def from_state(cls, s):
        g = cls(s.get("floor", 1.0))   # 1 cm: models trained before the floor existed
        g.tab_mu = [list(map(float, a)) for a in s["tab_mu"]]; g.tab_p = [list(map(float, a)) for a in s["tab_p"]]
        return g
