"""PFParticle records (16 raw columns, PFP_FIELDS in dataset.py) <-> model space (21 columns) for the set flow.

Raw columns: 0 track/shower score; 1-3 start point relative to the slice vertex (cm); per wire plane p (0, 1, 2) at
4 + 4p: hit count, summed charge (ADC), wire span, time span (ticks).

Model columns (PFP_MODEL_NAMES):
  0 logit of the score       1 score == 1 (flag)        2 score == 0 (flag)
  3-5 asinh-compressed start offset
  per plane p at 6 + 5p: has hits (flag), log count, log charge, log wire span, log time span
Flags are dequantised into [-1, -0.2) or (0.2, 1] (a gap around zero keeps decoding unambiguous); a field that does not
exist (the logit of an edge score, the hit columns of a plane without hits) is standard-normal noise, so the flow
learns "flag low => the rest is noise" (the flag-and-noise construction of the XSuM-MINERvA prong transform). Counts
and wire spans are dequantised with a uniform offset and decode exactly by flooring. Continuous columns are robustly
standardised and clipped at +-8, except the counts and wire spans, which must decode exactly.

Rebuilt for the public repository from the tests, the technote and every caller, since the original module
never made it into a push (the old data/ ignore rule quietly swallowed it).
"""
from __future__ import annotations

import numpy as np

N_PLANES = 3
PFP_DIM = 21
EDGE = 1e-6
PFP_MODEL_NAMES = ["logit_score", "score_is1", "score_is0", "asinh_dx", "asinh_dy", "asinh_dz"] + [
    f"{q}_p{p}" for p in range(N_PLANES) for q in ("has", "log_nhits", "log_charge", "log_dwire", "log_dtick")]
FLAG_COLS = [1, 2] + [6 + 5 * p for p in range(N_PLANES)]
CONT_COLS = [c for c in range(PFP_DIM) if c not in FLAG_COLS]
OFFSET_COLS = [3, 4, 5]
COUNT_COLS = [7 + 5 * p for p in range(N_PLANES)] + [9 + 5 * p for p in range(N_PLANES)]   # hits, wire span: not clipped,
CLIP = 8.0                                                                                # so that they decode exactly


def _dequant(flag, rng):
    u = 0.2 + 0.8 * rng.random(flag.shape)
    return np.where(flag, u, -u)


class PfpTransform:
    def __init__(self):
        self.s0 = np.ones(3)
        self.loc = np.zeros(PFP_DIM)
        self.scale = np.ones(PFP_DIM)

    def _unscaled(self, P, rng):
        P = np.asarray(P, np.float64); n = len(P)
        u = np.full((n, PFP_DIM), np.nan)
        sc = P[:, 0]
        is1 = sc >= 1 - EDGE; is0 = (sc <= EDGE) & ~is1
        inner = ~(is1 | is0)
        s = np.clip(sc, 2 * EDGE, 1 - 2 * EDGE)
        u[:, 0] = np.where(inner, np.log(s / (1 - s)), np.nan)
        u[:, 1] = _dequant(is1, rng); u[:, 2] = _dequant(is0, rng)
        u[:, 3:6] = np.arcsinh(P[:, 1:4] / self.s0)
        for p in range(N_PLANES):
            nh, q, dw, dt = (P[:, 4 + 4 * p + k] for k in range(4))
            has = nh > 0; c = 6 + 5 * p
            u[:, c] = _dequant(has, rng)
            j = 0.05 + 0.9 * rng.random((n, 2))           # dequantisation offsets, away from the integer edges
            u[:, c + 1] = np.where(has, np.log(np.clip(nh, 1, None) + j[:, 0]), np.nan)
            u[:, c + 2] = np.where(has, np.log(np.clip(q, 1e-3, None)), np.nan)
            u[:, c + 3] = np.where(has, np.log(np.clip(dw, 0, None) + 1 + j[:, 1]), np.nan)
            u[:, c + 4] = np.where(has, np.log1p(np.clip(dt, 0, None)), np.nan)
        return u

    def fit(self, P, seed=0):
        P = np.asarray(P, np.float64)
        for k in range(3):
            v = P[:, 1 + k][np.isfinite(P[:, 1 + k])]
            mad = 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else 1.0
            self.s0[k] = max(mad, 0.1)
        u = self._unscaled(P, np.random.default_rng(seed))
        for c in CONT_COLS:
            v = u[:, c][np.isfinite(u[:, c])]
            if len(v) == 0:
                continue
            self.loc[c] = np.median(v)
            # robust scale, floored at half the standard deviation: otherwise a spike far from the bulk (single-hit
            # PFParticles at zero wire span) gets flung tens of units out into model space
            sc = max(1.4826 * np.median(np.abs(v - self.loc[c])), 0.5 * np.std(v))
            self.scale[c] = sc if sc > 1e-6 else 1.0
        return self

    def forward(self, P, rng):
        u = self._unscaled(P, rng)
        x = (u - self.loc) / self.scale
        x = np.where(np.isfinite(x), x, rng.standard_normal(x.shape))
        xc = np.clip(x, -CLIP, CLIP); xc[:, COUNT_COLS] = x[:, COUNT_COLS]
        return xc.astype(np.float32)

    def inverse(self, x):
        """Model space -> the 16 raw columns."""
        u = np.asarray(x, np.float64) * self.scale + self.loc
        n = len(u); P = np.zeros((n, 4 + 4 * N_PLANES))
        is1 = u[:, 1] > 0; is0 = (u[:, 2] > 0) & ~is1
        inner = 1.0 / (1.0 + np.exp(-np.clip(u[:, 0], -40, 40)))
        P[:, 0] = np.where(is1, 1.0, np.where(is0, 0.0, np.clip(inner, 2 * EDGE, 1 - 2 * EDGE)))
        P[:, 1:4] = np.sinh(u[:, 3:6]) * self.s0
        for p in range(N_PLANES):
            c = 6 + 5 * p; has = u[:, c] > 0
            nh = np.maximum(1.0, np.floor(np.exp(np.clip(u[:, c + 1], -30, 30))))
            q = np.exp(np.clip(u[:, c + 2], -30, 30))
            dw = np.maximum(0.0, np.floor(np.exp(np.clip(u[:, c + 3], -30, 30))) - 1)
            dt = np.maximum(0.0, np.expm1(np.clip(u[:, c + 4], -30, 30)))
            for k, v in enumerate((nh, q, dw, dt)):
                P[:, 4 + 4 * p + k] = np.where(has, v, 0.0)
        return P

    def state(self):
        return {"s0": self.s0.tolist(), "loc": self.loc.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_state(cls, s):
        t = cls()
        t.s0, t.loc, t.scale = (np.asarray(s[k], np.float64) for k in ("s0", "loc", "scale"))
        return t
