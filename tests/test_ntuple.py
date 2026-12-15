"""NTupleDataset checked against the raw NTuple values, field by field. Needs a converted sample, which is
collaboration data and never committed: point XSUM_NTUPLE_SAMPLE at its stem (STEM.ntuple.parquet), e.g. the first 2,000 events of a PeLEE file:
    python scripts/curate/slim_ntuple.py data/ntuple/sample file.root   (or ak.to_parquet of tree.arrays(entry_stop=2000))
"""
import os
import pathlib

import awkward as ak
import numpy as np
import pytest

from xsum.ntuple.dataset import (NTupleDataset, NT_EVENT_FIELDS, NT_PFP_FIELDS, N_PFP_MAX, NT_PFP_COLUMNS, clean,
                                 FLASH_COLS)

STEM = os.environ.get("XSUM_NTUPLE_SAMPLE", "data/ntuple/sample")
pytestmark = pytest.mark.skipif(not pathlib.Path(STEM + ".ntuple.parquet").exists(), reason="no NTuple sample")


@pytest.fixture(scope="module")
def both():
    return NTupleDataset(STEM, n_max=32), ak.from_parquet(STEM + ".ntuple.parquet")


def test_events_and_ids(both):
    ds, a = both
    assert len(ds) == len(a)
    assert np.array_equal(ds.event_id[:, 0], ak.to_numpy(a.run)) and np.array_equal(ds.event_id[:, 2], ak.to_numpy(a.evt))
    key = ds.event_id[:, 0] * 10**6 + ds.event_id[:, 1]
    for k in np.unique(key):
        assert len(np.unique(ds.split[key == k])) == 1


def test_input_set(both):
    ds, a = both
    pdg = a.mc_pdg
    n_vis = ak.to_numpy(ak.sum((abs(pdg) != 12) & (abs(pdg) != 14) & (abs(pdg) != 16), axis=1))
    assert np.array_equal(ds.n_prim, n_vis)
    assert np.array_equal(ds.mask.sum(1), np.minimum(n_vis, 32))
    m = ds.mask
    assert (ds.feat[..., 0][m] >= 0).all()
    assert np.allclose(np.linalg.norm(ds.feat[..., 1:][m], axis=-1)[ds.feat[..., 0][m] > 1e-4], 1, atol=1e-3)
    assert (ds.cls[~m] == 0).all() and (ds.cls[m] > 0).all()
    # the highest-energy token of one event, recomputed by hand from the raw arrays, no shortcuts
    i = int(np.argmax(ds.n_prim > 1))
    E, px, py, pz = (np.asarray(a[k][i]) for k in ("mc_E", "mc_px", "mc_py", "mc_pz"))
    vis = ~np.isin(np.abs(np.asarray(a.mc_pdg[i])), [12, 14, 16])
    ke = (E - np.sqrt(np.maximum(E**2 - px**2 - py**2 - pz**2, 0)))[vis]
    assert np.isclose(ds.feat[i, 0, 0], ke.max(), rtol=1e-5)
    # numu CC: a muon among the tokens
    cc = ds.is_cc & (ds.nu_pdg == 14)
    assert ((ds.cls == 1) & m).any(1)[cc].mean() > 0.99


def test_flags(both):
    ds, a = both
    assert np.array_equal(ds.has_slice, ak.to_numpy(a.nslice) == 1)
    for f in (ds.matched, ds.is_nue_slice, ds.flash_found):
        assert not (f & ~ds.has_slice).any()
    assert np.array_equal(ds.is_nue_slice, ds.has_slice & (ak.to_numpy(a.slpdg) == 12))


def test_event_vector(both):
    ds, a = both
    ev = ds.event; s = ds.has_slice
    assert np.isnan(ev[~s]).all()
    m = ds.matched
    assert np.isfinite(ev[m][:, :3]).all() and np.isnan(ev[m][:, 3:6]).all()
    assert np.isfinite(ev[s & ~m][:, 3:6]).all() and np.isnan(ev[s & ~m][:, :3]).all()
    assert np.isfinite(ev[s][:, 6]).all() and ((ev[s, 6] >= 0) & (ev[s, 6] <= 1)).all()
    assert np.isnan(ev[s & ~ds.flash_found][:, FLASH_COLS]).all()
    i = int(np.argmax(m))
    for j, c in enumerate("xyz"):
        assert np.isclose(ev[i, j], float(a[f"reco_nu_vtx_sce_{c}"][i]) - float(a[f"true_nu_vtx_{c}"][i]), atol=1e-3)
    assert not (np.abs(np.nan_to_num(ev)) > 1e29).any()
    assert np.nanmedian(np.linalg.norm(ev[ds.matched, :3], axis=1)) < 3.0   # cm: a neutrino slice's vertex is close


def test_pfparticles(both):
    ds, a = both
    s = ds.has_slice
    assert np.array_equal(ds.pfp_mask.sum(1)[s], np.minimum(ds.n_pfp[s], N_PFP_MAX))
    assert not ds.pfp_mask[~s].any()
    P = ds.pfp
    assert not (np.abs(np.nan_to_num(P)) > 1e29).any()   # every missing-value marker became NaN
    gen = P[..., NT_PFP_FIELDS.index("generation")]
    g = np.where(ds.pfp_mask, gen, np.inf)
    assert (np.diff(g, axis=1)[ds.pfp_mask[:, 1:]] >= 0).all()   # primaries first
    # one event, field by field, against the raw branches in the same order
    i = int(np.argmax(s & (ds.n_pfp >= 2) & (ds.n_pfp <= N_PFP_MAX)))
    key = np.asarray(a.pfp_generation_v[i], np.int64) * 100000 - np.asarray(a.pfnhits[i], np.int64)
    o = np.argsort(key, kind="stable")
    vr = np.array([float(a[f"reco_nu_vtx_sce_{c}"][i]) for c in "xyz"])
    for f, b in NT_PFP_COLUMNS:
        if b is None or f == "pfpdg_track":
            continue
        raw = clean(np.asarray(a[b][i], np.float64))[o]
        if f.endswith(("dx", "dy", "dz")):
            raw = raw - vr["xyz".index(f[-1])]
        got = P[i, :len(o), NT_PFP_FIELDS.index(f)]
        both_ok = np.isfinite(raw) & np.isfinite(got)
        assert np.allclose(got[both_ok], raw[both_ok], rtol=1e-5, atol=1e-4), f
    assert np.array_equal(P[..., NT_PFP_FIELDS.index("has_trk_fit")][ds.pfp_mask] > 0,
                          np.isfinite(P[..., NT_PFP_FIELDS.index("trk_len")][ds.pfp_mask]))


def test_atoms_come_back_exactly(both):
    # the bookkeeping values (CosmicIP 9999, a contained fraction of exactly 0 or 1, the MCS cap) must survive the
    # transforms exactly, or analysis code that compares them with == quietly breaks
    from xsum.ntuple.transform import NtEventTransform, NtPfpTransform, design_mask
    ds, _ = both
    h = ds.has_slice
    y = np.where(design_mask(ds.matched[h], ds.flash_found[h]) > 0, ds.event[h], np.nan)
    tf = NtEventTransform().fit(y)
    assert ("cosmic_ip", 9999.0) in [(NT_EVENT_FIELDS[j], a) for j, a, _ in tf.atoms]
    x, m = tf.forward(y); r = tf.inverse(x, m)
    for j, a, t in tf.atoms:
        at = np.isfinite(y[:, j]) & (np.abs(y[:, j] - a) <= t)
        assert at.any() and np.all(r[at, j] == a), NT_EVENT_FIELDS[j]
    assert NtEventTransform.from_state(tf.state()).dim == tf.dim == len(NT_EVENT_FIELDS) + len(tf.atoms)
    P = ds.pfp[ds.pfp_mask]
    ptf = NtPfpTransform().fit(P)
    Q = ptf.inverse(ptf.forward(P, np.random.default_rng(0)))
    assert np.array_equal(np.isfinite(P), np.isfinite(Q))
    for j, atoms in ptf.atoms.items():
        for a, t in atoms:
            at = np.isfinite(P[:, j]) & (np.abs(P[:, j] - a) <= t)
            assert np.all(Q[at, j] == a), NT_PFP_FIELDS[j]


def test_pelee_records_round_trip(both):
    # feed the real events through the PeLEE writer as if the surrogate had produced them: the schema must be the
    # NTuple's, and every modelled branch must come back as the NTuple has it
    from xsum.ntuple.pelee import surrogate_records
    ds, raw = both
    G = {"slice": ds.has_slice, "matched": ds.matched, "nue": ds.is_nue_slice, "event": ds.event, "vtx": ds.reco_vtx,
         "P": ds.pfp, "pmask": ds.pfp_mask, "pick": np.full(len(ds), -1)}
    out = surrogate_records(G, raw, raw)
    assert out.fields == raw.fields
    assert all(str(ak.type(out[f]).content) == str(ak.type(raw[f]).content) for f in raw.fields)
    s = ds.has_slice & (ak.to_numpy(raw.n_pfps) <= N_PFP_MAX)
    for f in ("topological_score", "CosmicIP", "contained_fraction", "reco_nu_vtx_sce_x", "nslice", "n_pfps", "slpdg"):
        assert np.allclose(ak.to_numpy(out[f])[s], ak.to_numpy(raw[f])[s], rtol=1e-5, atol=1e-3), f
    for f in ("trk_len_v", "trk_sce_start_z_v", "pfp_vtx_x_v", "shr_energy_y_v", "pfpdg"):
        a, b = out[f][s], raw[f][s]
        # the reader orders PFParticles primaries-first by hits, the NTuple in Pandora's order: compare as sorted sets
        a = np.sort(ak.to_numpy(ak.flatten(ak.sort(a))).astype(float)); b = np.sort(ak.to_numpy(ak.flatten(ak.sort(b))).astype(float))
        ok = (np.abs(a) < 1e30) & (np.abs(b) < 1e30) & (b != -1)
        assert np.allclose(a[ok], b[ok], rtol=1e-4, atol=1e-3), f


def test_wall_coordinates(both):
    # the track geometry goes into wall coordinates and comes back as it was; an exiting track has f near 1; the input
    # particles carry a range and a distance to the wall that agree with where they start
    from xsum.ntuple.geometry import END, token_physics
    from xsum.ntuple.train import pfp_vertex
    from xsum.ntuple.transform import NtPfpTransform
    ds, _ = both
    P, V = ds.pfp[ds.pfp_mask].astype(np.float64), pfp_vertex(ds)
    ptf = NtPfpTransform(geometry=True).fit(P, 0, V)
    E = ptf.geometry.encode(P, V)
    assert np.nanmean(np.abs(E[:, END[0]] - 1) < 0.01) > 0.05   # the wall, piled up at one number
    G = ptf.geometry.decode(E, V)
    assert np.array_equal(np.isfinite(P), np.isfinite(G)) and np.allclose(P[np.isfinite(P)], G[np.isfinite(G)], rtol=1e-5, atol=1e-4)
    t = NtPfpTransform.from_state(ptf.state())
    Q = t.inverse(t.forward(P, np.random.default_rng(0), V), V)
    assert np.array_equal(np.isfinite(P), np.isfinite(Q))
    tp = token_physics(ds.cls, ds.feat, ds.ctx, ds.mask)
    assert tp.shape == ds.mask.shape + (4,) and np.array_equal(tp, ds.tok_physics) and (tp[~ds.mask] == 0).all()
    assert (tp[..., 2] <= np.maximum(tp[..., 0], tp[..., 1]) + 1e-6).all()


def test_pfp_summary_closure(both):
    # the summaries are finite, one row per event; a sample against itself (a resampled copy) closes at ~0.5
    from xsum.ntuple.closure import SUMMARY_NAMES, pfp_summary, summary_closure, truth_summary
    ds, _ = both
    ev = np.where(ds.has_slice & ds.matched)[0]
    S = pfp_summary(ds.pfp[ev], ds.pfp_mask[ev])
    assert S.shape == (len(ev), len(SUMMARY_NAMES)) and np.isfinite(S).all()
    X = truth_summary(ds, ev)
    perm = np.random.default_rng(1).permutation(len(ev))
    M = summary_closure(S, S[perm], X, np.zeros((len(ev), 3)), np.zeros((len(ev), 3)))
    assert abs(M["truth_plus_vertex"] - 0.5) < 0.1 and M["summary_only"] < 0.65


def test_pfp_rules(both):
    # every real row obeys the rules, enforcing them leaves real rows alone, and noisy rows come out obeying them
    from xsum.ntuple.rules import broken, enforce_pfp_rules
    ds, _ = both
    P = ds.pfp[ds.pfp_mask].astype(np.float64)
    assert max(broken(P).values()) == 0
    Q = enforce_pfp_rules(P, "planes")
    assert np.array_equal(np.isfinite(P), np.isfinite(Q)) and np.allclose(P[np.isfinite(P)], Q[np.isfinite(Q)], atol=1e-4)
    noisy = P * (1 + np.random.default_rng(0).normal(0, 0.05, P.shape))
    assert max(broken(enforce_pfp_rules(noisy)).values()) == 0
