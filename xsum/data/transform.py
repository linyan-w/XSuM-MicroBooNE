"""The 9-column event vector <-> model space for the event flow.

Raw columns (EVENT_FIELDS, built in dataset.py), NaN where a column does not exist for the event:
  0-2  dvtx_x/y/z        slice vertex minus the true vertex nu_vtx (cm); exists for a matched slice
  3    nu_score          Pandora's neutrino score of the slice, in [0, 1]
  4    flashmatch_score  the slice's flash-match score (9999 when no match was attempted)
  5    flash_pe          total PE of the brightest beam-window flash; exists when a flash was found
  6-7  flash_y, flash_z  its barycentre (cm)
  8    flash_time        its time (us), inside BEAM_WINDOW_US

Model columns (MODEL_NAMES): the vertex residual asinh-compressed (millimetre core, centimetre space-charge shift and
tails), the score as a logit, the flash-match score and the PE as logs, the flash time as a logit onto the beam window;
then robust standardisation (median, 1.4826 MAD) and a clip at +-clip, the XSuM-MINERvA convention. A column that does
not exist is zero in model space with mask 0, and NaN after inverse().

Rebuilt for the public repository from the tests, the technote and every caller, since the original module
never made it into a push (the old data/ ignore rule quietly swallowed it).
"""
from __future__ import annotations

import numpy as np

from ..constants import BEAM_WINDOW_US

MODEL_NAMES = ["dvtx_x", "dvtx_y", "dvtx_z", "logit_nu_score", "log_flashmatch", "log_flash_pe", "flash_y",
               "flash_z", "logit_flash_time"]
VTX_COLS = [0, 1, 2]
FLASH_COLS = [5, 6, 7, 8]
ASINH_COLS = [0, 1, 2]
EPS = 1e-6            # floor for the log columns
LOGIT_EPS = 1e-3      # how close to 0 or 1 the logit columns may get; the edge values land at +-log((1 - eps) / eps).
                      # 1e-3 won the scan (scripts/nersc/scan_logit_eps.sh); 1e-6 left the nu score's zeros as a spike
FLASH_Q = 1e-3        # flash_window='fit': the window runs from this quantile of the training flash times to 1 - it


def design_mask(matched, flash_found) -> np.ndarray:
    """[n, 9] in {0, 1}: which columns are targets of the flow by design. The vertex residual only for a matched slice
    (a wrong slice's vertex carries no information about the interaction), the flash columns only with a flash."""
    matched = np.asarray(matched, bool); flash_found = np.asarray(flash_found, bool)
    m = np.ones((len(matched), len(MODEL_NAMES)), np.float32)
    m[:, VTX_COLS] = matched[:, None]
    m[:, FLASH_COLS] = flash_found[:, None]
    return m


def _logit(p, eps=LOGIT_EPS):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(u):
    return 1.0 / (1.0 + np.exp(-np.clip(u, -40, 40)))


class EventTransform:
    def __init__(self, clip: float = 8.0, logit_eps: float = LOGIT_EPS, flash_window: str = "fixed"):
        self.clip = clip
        self.logit_eps = logit_eps   # the nu score and the flash time; too small and edge values become lone spikes
        # "fixed": the logit maps the nominal 3-5 us window. "fit": it maps the range the flashes actually occupy, so the
        # sharp start of the beam spill (~3.6 us, well inside the nominal window) sits at the logit's edge, where a box
        # turns into a smooth bump, instead of in the middle of the range, where the flow has to draw a cliff
        self.flash_window = flash_window
        self.window = tuple(BEAM_WINDOW_US)
        self.s0 = np.ones(len(ASINH_COLS))
        self.loc = np.zeros(len(MODEL_NAMES))
        self.scale = np.ones(len(MODEL_NAMES))

    # raw <-> unscaled ------------------------------------------------------------------------------------------
    def _unscaled(self, y):
        y = np.asarray(y, np.float64)
        u = np.empty_like(y)
        u[:, 0:3] = y[:, 0:3]
        u[:, 3] = _logit(y[:, 3], self.logit_eps)
        u[:, 4] = np.log(np.clip(y[:, 4], EPS, None))
        u[:, 5] = np.log(np.clip(y[:, 5], EPS, None))
        u[:, 6:8] = y[:, 6:8]
        lo, hi = self.window
        u[:, 8] = _logit((y[:, 8] - lo) / (hi - lo), self.logit_eps)
        return np.where(np.isfinite(y), u, np.nan)

    def _raw(self, u):
        y = np.empty_like(u)
        y[:, 0:3] = u[:, 0:3]
        y[:, 3] = _sigmoid(u[:, 3])
        y[:, 4] = np.exp(u[:, 4])
        y[:, 5] = np.exp(u[:, 5])
        y[:, 6:8] = u[:, 6:8]
        lo, hi = self.window
        y[:, 8] = lo + (hi - lo) * _sigmoid(u[:, 8])
        return y

    def _compress(self, u):
        w = u.copy(); w[:, ASINH_COLS] = np.arcsinh(u[:, ASINH_COLS] / self.s0)
        return w

    def _decompress(self, w):
        u = w.copy(); u[:, ASINH_COLS] = np.sinh(w[:, ASINH_COLS]) * self.s0
        return u

    @staticmethod
    def _robust(v):
        v = v[np.isfinite(v)]
        if len(v) == 0:
            return 0.0, 1.0
        loc = float(np.median(v)); sc = float(1.4826 * np.median(np.abs(v - loc)))
        if not sc > 0:
            sc = float(np.std(v)) if np.std(v) > 0 else 1.0
        return loc, sc

    # public API --------------------------------------------------------------------------------------------------
    def fit(self, y):
        """y [n, 9] raw, NaN where a column is not a target."""
        if self.flash_window == "fit":
            t = np.asarray(y, np.float64)[:, 8]; t = t[np.isfinite(t)]
            if len(t):
                lo, hi = np.quantile(t, [FLASH_Q, 1 - FLASH_Q]); pad = 0.002 * (hi - lo)
                self.window = (float(lo - pad), float(hi + pad))
        u = self._unscaled(y)
        self.s0 = np.array([max(self._robust(u[:, c])[1], 1e-3) for c in ASINH_COLS])
        w = self._compress(u)
        for c in range(w.shape[1]):
            self.loc[c], self.scale[c] = self._robust(w[:, c])
        return self

    def forward(self, y):
        """Returns (x [n, 9] float32, m [n, 9] float32): model space, zero where the raw column is NaN (m = 0)."""
        y = np.asarray(y, np.float64)
        m = np.isfinite(y)
        w = self._compress(self._unscaled(np.where(m, y, 0.0)))
        x = np.clip((w - self.loc) / self.scale, -self.clip, self.clip)
        x = np.where(m & np.isfinite(x), x, 0.0)
        return x.astype(np.float32), m.astype(np.float32)

    def inverse(self, x, m=None):
        """Model space -> raw columns; NaN where m == 0."""
        x = np.asarray(x, np.float64)
        y = self._raw(self._decompress(x * self.scale + self.loc))
        if m is not None:
            y = np.where(np.asarray(m) > 0, y, np.nan)
        return y

    def state(self):
        return {"clip": self.clip, "logit_eps": self.logit_eps, "flash_window": self.flash_window,
                "window": list(self.window), "s0": self.s0.tolist(), "loc": self.loc.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_state(cls, s):
        # checkpoints from before these options: clip 1e-6, the nominal window
        t = cls(float(s["clip"]), float(s.get("logit_eps", 1e-6)), s.get("flash_window", "fixed"))
        t.window = tuple(s.get("window", BEAM_WINDOW_US))
        t.s0, t.loc, t.scale = (np.asarray(s[k], np.float64) for k in ("s0", "loc", "scale"))
        return t
