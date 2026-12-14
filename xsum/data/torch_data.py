"""Torch view of an EventDataset: model-space targets per event, a collate that trims padding, and the length-bucketed
batch sampler of XSuM-MINERvA.

Batch keys (what xsum.models.surrogate.Surrogate.losses reads):
  cls [B, n] long, feat [B, n, 4], mask [B, n] bool, ctx [B, 3]         the input set and the true vertex
  flags [B, 4]                                                         slice, matched, nu_e, flash (0 without a slice)
  npfp [B] long                                                        N_PFP - 1, clipped to 0..9
  x [B, 9], dmask [B, 9]                                               event flow target in model space and its mask;
                                                                       the design mask is applied here, so a column that
                                                                       is not a target (a wrong slice's vertex, the flash
                                                                       without a flash) is zero in x, as at sampling time
  pfp [B, N, 21], pmask [B, N] bool                                    PFParticle records in model space (with a ptf)

Rebuilt for the public repository from the tests, the technote and every caller, since the original module
never made it into a push (the old data/ ignore rule quietly swallowed it).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import N_PFP_MAX
from .pfp_tf import PFP_DIM
from .transform import design_mask


class TorchEvents(Dataset):
    def __init__(self, ds, idx, tf, ptf=None, seed: int = 0, tok_physics: bool = False):
        """tok_physics: append ds.tok_physics to each particle's features (the NTuple layout's ranges and walls)."""
        self.ds, self.idx = ds, np.asarray(idx)
        self.tok_physics = tok_physics
        idx = self.idx
        has = ds.has_slice[idx]
        self.flags = np.stack([has, ds.matched[idx], ds.is_nue_slice[idx], ds.flash_found[idx]], 1).astype(np.float32)
        self.npfp = np.clip(ds.n_pfp[idx] - 1, 0, N_PFP_MAX - 1).astype(np.int64)
        x, m = tf.forward(ds.event[idx])
        dmask_fn = getattr(tf, "design_mask", design_mask)   # the NTuple transform brings its own layout
        dm = m * dmask_fn(ds.matched[idx], ds.flash_found[idx]) * has[:, None]
        self.x = np.where(dm > 0, x, 0.0).astype(np.float32)
        self.dmask = dm.astype(np.float32)
        self.ptf = ptf
        if ptf is not None:
            rng = np.random.default_rng(seed)
            pm = ds.pfp_mask[idx]
            self.pmask = pm
            self.pfp = np.zeros((len(idx), N_PFP_MAX, getattr(ptf, "dim", PFP_DIM)), np.float32)
            if pm.any():
                if getattr(ptf, "geometry", None) is not None:   # wall coordinates need each row's reconstructed vertex
                    vtx = np.broadcast_to(ds.reco_vtx[idx][:, None, :], pm.shape + (3,))[pm]
                    self.pfp[pm] = ptf.forward(ds.pfp[idx][pm], rng, vtx)
                else:
                    self.pfp[pm] = ptf.forward(ds.pfp[idx][pm], rng)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        e = self.idx[i]; ds = self.ds
        feat = np.concatenate([ds.feat[e], ds.tok_physics[e]], -1) if self.tok_physics else ds.feat[e]
        item = {"cls": ds.cls[e], "feat": feat, "mask": ds.mask[e], "ctx": ds.ctx[e],
                "flags": self.flags[i], "npfp": self.npfp[i], "x": self.x[i], "dmask": self.dmask[i]}
        if self.ptf is not None:
            item["pfp"] = self.pfp[i]; item["pmask"] = self.pmask[i]
        return item


def collate(batch):
    """Stack the items and trim the token and PFParticle axes to the longest event in the batch (at least 1)."""
    out = {}
    n = max(1, max(int(b["mask"].sum()) for b in batch))
    out["cls"] = torch.from_numpy(np.stack([b["cls"][:n] for b in batch]).astype(np.int64))
    out["feat"] = torch.from_numpy(np.stack([b["feat"][:n] for b in batch]).astype(np.float32))
    out["mask"] = torch.from_numpy(np.stack([b["mask"][:n] for b in batch]).astype(bool))
    for k, dt in (("ctx", np.float32), ("flags", np.float32), ("x", np.float32), ("dmask", np.float32)):
        out[k] = torch.from_numpy(np.stack([b[k] for b in batch]).astype(dt))
    out["npfp"] = torch.from_numpy(np.array([b["npfp"] for b in batch], np.int64))
    if "pfp" in batch[0]:
        N = max(1, max(int(b["pmask"].sum()) for b in batch))
        out["pfp"] = torch.from_numpy(np.stack([b["pfp"][:N] for b in batch]).astype(np.float32))
        out["pmask"] = torch.from_numpy(np.stack([b["pmask"][:N] for b in batch]).astype(bool))
    return out


class BucketBatchSampler(torch.utils.data.Sampler):
    """Shuffled, length-bucketed batches (XSuM-MINERvA): events are shuffled, cut into chunks of `bucket_batches`
    batches, each chunk sorted by token count and split into batches, and the batches shuffled; incomplete batches are
    dropped."""

    def __init__(self, lengths, bs, seed=0, bucket_batches=50):
        self.lengths = np.asarray(lengths); self.bs = bs; self.rng = np.random.default_rng(seed)
        self.chunk = bs * bucket_batches
        self.n_batches = sum(len(self.lengths[i:i + self.chunk]) // bs for i in range(0, len(self.lengths), self.chunk))

    def __iter__(self):
        perm = self.rng.permutation(len(self.lengths)); batches = []
        for i in range(0, len(perm), self.chunk):
            c = perm[i:i + self.chunk]; c = c[np.argsort(self.lengths[c], kind="stable")]
            batches += [c[j:j + self.bs] for j in range(0, len(c) - self.bs + 1, self.bs)]
        for j in self.rng.permutation(len(batches)):
            yield batches[j].tolist()

    def __len__(self):
        return self.n_batches
