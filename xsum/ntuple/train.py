"""Training and evaluation of the surrogate on the PeLEE NTuples.

The same two stages as the open-sample version (xsum.train.event_stage, xsum.train.pfp_stage), with the NTuple layout,
and a validation that builds up to the real test: the nu_mu CC cut-flow, efficiency and purity after every cut, full
simulation against surrogate."""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ..constants import N_CLASSES
from ..eval.metrics import binary_metrics, multiclass_metrics, sample_vs_real_1d
from ..models.surrogate import Surrogate, N_PFP_CLASSES
from ..train.event_stage import to_dev
from ..train.pfp_stage import make_loaders
from .closure import closure_from_generated
from .cutflow import CUTS, efficiency_purity, numu_cc_signal
from .dataset import NTupleDataset, NT_EVENT_FIELDS, NT_PFP_FIELDS
from .generate import analysis_vars, generate, real_events, truth_vars
from .geometry import N_TOKEN_PHYSICS
from .transform import DEFAULT_QUANTILE_EVENT, NtEventTransform, NtPfpTransform, PFP_KINDS, design_mask

FLAG_NAMES = ["slice", "matched", "nue", "flash"]


def _build(c, tf, pfp_dim=None):
    """The model for a fitted event transform (its dim includes the atom flags) and, for the second stage, a PFParticle dim."""
    return Surrogate(c["d_model"], 4, c["n_layers"], c["flow_hidden"], c["flow_layers"], n_classes=c["n_classes"],
                     pfp=pfp_dim is not None, pfp_layers=c.get("pfp_layers", 3), event_dim=tf.dim,
                     pfp_dim=pfp_dim or 1, vtx_cols=tf.vtx_cols, flash_cols=tf.flash_cols, wrong_vtx_cols=tf.wrong_cols,
                     n_tok_extra=N_TOKEN_PHYSICS if c.get("tok_physics") else 0)


def pfp_vertex(ds, rows=None, mask=None):
    """The reconstructed vertex of every PFParticle row, ds.pfp[rows][mask] order, for the wall coordinates."""
    v = ds.reco_vtx if rows is None else ds.reco_vtx[rows]
    m = ds.pfp_mask if mask is None else mask
    return np.broadcast_to(v[:, None, :], m.shape + (3,))[m]


def _loop(model, ld, opt, sched, epochs, device, t0, save, select=lambda va: sum(va.values()), log_every=100):
    hist, best, step = [], np.inf, 0
    for ep in range(epochs):
        model.train(); agg = {}
        for b in ld["train"]:
            b = to_dev(b, device); L = model.losses(b); loss = sum(L.values())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            for k, v in L.items(): agg[k] = agg.get(k, 0) + v.item()
            if step % log_every == 0:
                print(f"  step {step} " + " ".join(f"{k} {v.item():.4f}" for k, v in L.items()), flush=True)
        model.eval(); va = {}
        with torch.no_grad():
            for b in ld["val"]:
                for k, v in model.losses(to_dev(b, device)).items(): va[k] = va.get(k, 0) + v.item() / max(1, len(ld["val"]))
        tot = select(va)
        hist.append({"epoch": ep, "train": {k: v / max(1, len(ld["train"])) for k, v in agg.items()}, "val": va, "time": time.time() - t0})
        print(f"epoch {ep}: val " + " ".join(f"{k} {v:.4f}" for k, v in va.items()) + f"  selected {tot:.4f}  [{time.time()-t0:.0f} s]", flush=True)
        if np.isfinite(tot) and tot < best:
            best = tot; save()
    return hist


def train_event(stems, out_dir, epochs=30, bs=512, lr=3e-4, seed=0, device="cuda", d_model=128, n_layers=4,
                flow_hidden=512, flow_layers=4, workers=2, bucket=True, n_events=None, holdout=None,
                quantile=DEFAULT_QUANTILE_EVENT, tok_physics=True):
    """tok_physics: each true particle also carries its expected range and distance to the wall (xsum.ntuple.geometry)."""
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
    ds = NTupleDataset(stems, n_events=n_events)
    apply_holdout(ds, holdout)
    ok = (ds.split == 0) & ds.has_slice
    tf = NtEventTransform(quantile).fit(np.where(design_mask(ds.matched[ok], ds.flash_found[ok]) > 0, ds.event[ok], np.nan), seed)
    idx, tds, ld = make_loaders(ds, tf, None, bs, seed, workers, bucket, tok_physics)
    print(ds.summary(), flush=True)
    print("event atoms (exact values with their own flag): "
          + (", ".join(f"{NT_EVENT_FIELDS[j]}={a:g}" for j, a, _ in tf.atoms) or "none"), flush=True)
    c = {"layout": "ntuple", "d_model": d_model, "n_layers": n_layers, "flow_hidden": flow_hidden, "flow_layers": flow_layers,
         "n_classes": N_CLASSES, "active_only": False, "n_events": n_events, "seed": seed,
         "holdout": sorted(int(h) for h in holdout) if holdout else None, "tok_physics": bool(tok_physics),
         "quantile_event": sorted(NT_EVENT_FIELDS[j] for j, cl in enumerate(tf.cols) if cl.kind == "quantile"),
         "stems": [stems] if isinstance(stems, str) else list(stems)}
    model = _build(c, tf).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(ld["train"])), pct_start=0.05)
    print(f"event stage: {sum(p.numel() for p in model.parameters())/1e6:.2f} M parameters, {len(idx['train'])} train events", flush=True)
    save = lambda: torch.save({"model": model.state_dict(), "transform": tf.state(), "config": c}, out / "model.pt")
    hist = _loop(model, ld, opt, sched, epochs, device, t0, save)
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return out / "model.pt"


def train_pfp(stems, out_dir, init_from, epochs=120, bs=512, lr=2e-4, seed=0, device="cuda", pfp_layers=3, workers=2,
              bucket=True, only_pfp=True, n_events=None, quantile=None, geometry=True):
    """geometry: generate the track geometry in wall coordinates (xsum.ntuple.geometry). only_pfp: freeze everything but
    the PFParticle flow (the default); False lets the encoder keep learning for the PFParticles too, with the event
    losses still in the objective so the event stage holds its ground."""
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
    ck = torch.load(init_from, map_location=device, weights_only=False); c = dict(ck["config"], pfp_layers=pfp_layers)
    ds = NTupleDataset(stems, n_events=n_events if n_events is not None else c.get("n_events"))
    apply_holdout(ds, c.get("holdout"))
    tf = NtEventTransform.from_state(ck["transform"])
    rows = ds.pfp_mask & ((ds.split == 0) & ds.has_slice)[:, None]
    ptf = NtPfpTransform(quantile, geometry).fit(ds.pfp[rows], seed, pfp_vertex(ds, mask=rows))
    c["quantile_pfp"] = sorted(ptf.quantile); c["pfp_geometry"] = bool(geometry)
    idx, tds, ld = make_loaders(ds, tf, ptf, bs, seed, workers, bucket, c.get("tok_physics", False))
    model = _build(c, tf, ptf.dim).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"PFParticle stage: {int(ds.pfp_mask.sum())} PFParticles, {ptf.dim} model columns; warm start: {len(missing)} new tensors", flush=True)
    print("PFParticle atoms: " + (", ".join(f"{NT_PFP_FIELDS[j]}=" + "/".join(f"{a:g}" for a, _ in v) for j, v in ptf.atoms.items()) or "none"), flush=True)
    if only_pfp:
        for n_, p_ in model.named_parameters(): p_.requires_grad = n_.startswith("pfpflow.")
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(ld["train"])), pct_start=0.05)
    c.update(pfp=True, only_pfp=only_pfp)
    save = lambda: torch.save({"model": model.state_dict(), "transform": tf.state(), "pfp_transform": ptf.state(), "config": c}, out / "model.pt")
    hist = _loop(model, ld, opt, sched, epochs, device, t0, save, select=(lambda va: va["pfp"]) if only_pfp else (lambda va: sum(va.values())))
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return out / "model.pt"


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False); c = ck["config"]
    ptf = NtPfpTransform.from_state(ck["pfp_transform"]) if "pfp_transform" in ck else None
    tf = NtEventTransform.from_state(ck["transform"])
    m = _build(c, tf, ptf.dim if ptf else None).to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, tf, ptf, c


def _auc(Xr, Xf, seed, max_iter=200):
    n = min(len(Xr), len(Xf))
    if n < 20:
        return float("nan")
    rng = np.random.default_rng(seed); Xr, Xf = Xr[rng.permutation(len(Xr))[:n]], Xf[rng.permutation(len(Xf))[:n]]
    X = np.concatenate([Xr, Xf]); y = np.r_[np.ones(n), np.zeros(n)]; h = n // 2
    tr = np.r_[np.arange(h), n + np.arange(h)]; ts = np.r_[np.arange(h, n), n + np.arange(h, n)]
    c = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, early_stopping=True, random_state=seed).fit(X[tr], y[tr])
    return float(roc_auc_score(y[ts], c.predict_proba(X[ts])[:, 1]))


def _auc_by_column(R, F, names, seed, n_max=60_000):
    """Single-column classifier AUC, raw values with NaN where a column does not exist (the classifier handles it)."""
    rng = np.random.default_rng(seed)
    R = R[rng.permutation(len(R))[:n_max]]; F = F[rng.permutation(len(F))[:n_max]]
    return {nm: _auc(R[:, j:j + 1], F[:, j:j + 1], seed, max_iter=100) for j, nm in enumerate(names)
            if np.isfinite(R[:, j]).any() or np.isfinite(F[:, j]).any()}


def apply_holdout(ds, codes):
    """Take the events of the given GENIE interaction codes (10 = MEC) out of the training and validation splits; they
    stay in the test split, where the holdout model meets them for the first time."""
    if codes:
        ds.split[(ds.split < 2) & np.isin(ds.interaction, list(codes))] = 3


def eval_rows(ds, split, interaction=None):
    rows = np.arange(len(ds)) if split == "all" else np.where(ds.split == {"train": 0, "val": 1, "test": 2}[split])[0]
    if interaction:
        rows = rows[np.isin(ds.interaction[rows], list(interaction))]
    return rows


def eval_loader(ds, rows, tf, ptf, bs, seed, tok_physics=False):
    from torch.utils.data import DataLoader
    from ..data.torch_data import TorchEvents, collate
    return DataLoader(TorchEvents(ds, rows, tf, ptf, seed, tok_physics), batch_size=bs, shuffle=False, collate_fn=collate)


@torch.no_grad()
def evaluate(path, stems, out_dir, device="cuda", n_steps=64, seed=0, split="test", bs=512, n_events=None, pool=True,
             interaction=None):
    """Flags, multiplicity, event and PFParticle marginals, classifier closure, and the nu_mu CC cut-flow, full simulation
    (the NTuple) against the surrogate on the same events. split: test | val | all (all is in-sample: it checks the
    plumbing, not the physics). pool: cosmic-dominated slices take their record from the real pool instead of the flows.
    interaction: only events of these GENIE interaction codes (the holdout study). Both sides of every classifier go
    through the same transform, so they differ only in what was sampled. Writes metrics.json, samples.npz (per-event
    analysis quantities, real and surrogate, for the ensemble and the figures) and figures/."""
    out = pathlib.Path(out_dir); (out / "figures").mkdir(parents=True, exist_ok=True)
    model, tf, ptf, c = load_model(path, device)
    ds = NTupleDataset(stems, n_events=n_events if n_events is not None else c.get("n_events"))
    apply_holdout(ds, c.get("holdout"))
    idx = eval_rows(ds, split, interaction)
    G = generate(model, tf, ptf, ds, idx, eval_loader(ds, idx, tf, ptf, bs, seed, c.get("tok_physics", False)), n_steps, device,
                 seed, pool)
    R = real_events(ds, idx); S = G["S"]
    has = R["slice"]; sl = G["slice"]
    M = {"split": split, "n_events": int(len(idx)), "interaction": list(interaction) if interaction else None,
         "holdout": c.get("holdout"), "seed": seed, "cosmic_pool": bool(pool), "pfp_rules": True, "n_pooled": int((G["pick"] >= 0).sum()),
         "event_atoms": [[NT_EVENT_FIELDS[j], a] for j, a, _ in tf.atoms],
         "flags": {"slice": binary_metrics(has.astype(int), S["p"][:, 0])}}
    flags = np.stack([R["slice"], R["matched"], R["nue"], R["flash"]], 1)
    for j, k in enumerate(FLAG_NAMES[1:], start=1):
        if has.any() and len(np.unique(flags[has, j])) > 1:
            M["flags"][k] = binary_metrics(flags[has, j].astype(int), S["p"][has, j])
    fake = np.stack([G["slice"], G["matched"], G["nue"], G["flash"]], 1)
    M["rates"] = {"slice_true": float(has.mean()), "slice_sampled": float(sl.mean())}
    for j, k in enumerate(FLAG_NAMES[1:], start=1):
        M["rates"][k + "_true"] = float(flags[has, j].mean()) if has.any() else float("nan")
        M["rates"][k + "_sampled"] = float(fake[sl, j].mean()) if sl.any() else float("nan")
    yn = R["npfp"]
    M["multiplicity"] = multiclass_metrics(yn[has], S["pn"][has]) if has.sum() > 1 else {}
    M["multiplicity"]["marginal_true"] = np.bincount(yn[has], minlength=N_PFP_CLASSES).tolist()
    M["multiplicity"]["marginal_sampled"] = np.bincount(G["npfp"][sl], minlength=N_PFP_CLASSES).tolist()
    # event vector, decoded; real columns masked by design as in training
    yr = np.where(design_mask(R["matched"], R["flash"]) > 0, R["event"], np.nan)[has]
    yf = G["event"][sl]
    M["event"] = {n: sample_vs_real_1d(yr[np.isfinite(yr[:, j]), j], yf[np.isfinite(yf[:, j]), j])
                  for j, n in enumerate(NT_EVENT_FIELDS) if np.isfinite(yr[:, j]).sum() > 1 and np.isfinite(yf[:, j]).sum() > 1}
    xr, _ = tf.forward(yr, seed); xf, _ = tf.forward(yf, seed + 1)
    fr = np.concatenate([flags[has, 1:4], yn[has][:, None]], 1).astype(float)
    ff = np.concatenate([fake[sl, 1:4], G["npfp"][sl][:, None]], 1).astype(float)
    M["classifier_auc_event"] = _auc(np.concatenate([fr, xr], 1), np.concatenate([ff, xf], 1), seed)
    M["auc_by_variable_event"] = _auc_by_column(np.concatenate([fr, yr], 1), np.concatenate([ff, yf], 1),
                                                ["matched", "nue", "flash", "npfp"] + list(NT_EVENT_FIELDS), seed)
    sig = numu_cc_signal(ds.is_cc[idx], ds.nu_pdg[idx], ds.ctx[idx])
    T = truth_vars(ds, idx)
    if ptf is not None:
        Ar, Af = analysis_vars(R), analysis_vars(G)
        pr = R["P"][R["pmask"]]; pf = G["P"][G["pmask"]]
        M["pfp"] = {f: sample_vs_real_1d(pr[np.isfinite(pr[:, j]), j], pf[np.isfinite(pf[:, j]), j])
                    for j, f in enumerate(NT_PFP_FIELDS) if np.isfinite(pr[:, j]).sum() > 1 and np.isfinite(pf[:, j]).sum() > 1}
        M["n_pfp_real"], M["n_pfp_sampled"] = int(len(pr)), int(len(pf))
        vr = np.broadcast_to(R["vtx"][:, None, :], R["pmask"].shape + (3,))[R["pmask"]]
        vf = np.broadcast_to(G["vtx"][:, None, :], G["pmask"].shape + (3,))[G["pmask"]]
        xpr = ptf.forward(pr, np.random.default_rng(seed), vr); xpf = ptf.forward(pf, np.random.default_rng(seed + 1), vf)
        M["classifier_auc_pfp"] = _auc(xpr[:, ptf.cont_cols], xpf[:, ptf.cont_cols], seed)
        M["auc_by_variable_pfp"] = _auc_by_column(pr, pf, NT_PFP_FIELDS, seed)
        M["closure_pfp_summary"] = closure_from_generated(ds, idx, R, G, seed)   # like XSuM-MINERvA's closure_prongs
        M["pfp_atoms"] = {NT_PFP_FIELDS[j]: [a for a, _ in v] for j, v in ptf.atoms.items()}
        M["cutflow"] = {"full_sim": efficiency_purity(Ar["passed"], sig), "surrogate": efficiency_purity(Af["passed"], sig)}
        np.savez_compressed(out / "samples.npz", signal=sig, interaction=ds.interaction[idx], event_id=ds.event_id[idx],
                            **{f"real_{k}": v for k, v in Ar.items()}, **{f"sur_{k}": v for k, v in Af.items()},
                            **T, real_n_pfp=(R["npfp"] + 1) * R["slice"], sur_n_pfp=(G["npfp"] + 1) * G["slice"])
        _cutflow_figure(M["cutflow"], out / "figures" / "cutflow_numu_cc.png", split)
        _pfp_figure(pr, pf, out / "figures" / "pfp_marginals.png")
    _event_figure(yr, yf, out / "figures" / "event_marginals.png")
    (out / "metrics.json").write_text(json.dumps(M, indent=1, default=float))
    return M


def _cutflow_figure(C, path, split):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(CUTS))
    for key, col, ls, lab in (("full_sim", "C0", "-", "full simulation"), ("surrogate", "C1", "--", "surrogate")):
        e = np.array([r["efficiency"] for r in C[key]]) * 100; p = np.array([r["purity"] for r in C[key]]) * 100
        a1.plot(x, e, ls, color=col, marker="o", label=f"{lab}: efficiency"); a1.plot(x, p, ls, color=col, marker="s", mfc="none", label=f"{lab}: purity")
    for q, mk in (("efficiency", "o"), ("purity", "s")):
        r = np.array([s[q] for s in C["surrogate"]]); f = np.array([s[q] for s in C["full_sim"]])
        er = np.hypot(np.array([s[q + "_err"] for s in C["surrogate"]]) / np.maximum(f, 1e-9),
                      r * np.array([s[q + "_err"] for s in C["full_sim"]]) / np.maximum(f, 1e-9) ** 2)
        a2.errorbar(x + (0.08 if q == "purity" else -0.08), r / np.maximum(f, 1e-9), er, fmt=mk, color="C1", mfc="none" if q == "purity" else "C1", capsize=2)
    a2.axhline(1, color="0.5", lw=0.8)
    a1.set_ylabel("efficiency, purity (%)"); a1.set_ylim(0, 100); a1.legend(frameon=False, fontsize=8)
    a1.set_title(f"nu_mu CC selection after each cut ({split})", fontsize=10)
    a2.set_ylabel("surrogate / full sim."); a2.set_xticks(x); a2.set_xticklabels(CUTS, rotation=30, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _event_figure(yr, yf, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(4, 4, figsize=(15, 11))
    for j, (ax, nm) in enumerate(zip(axs.flat, NT_EVENT_FIELDS)):
        r, f = yr[np.isfinite(yr[:, j]), j], yf[np.isfinite(yf[:, j]), j]
        if len(r) == 0:
            ax.set_title(nm, fontsize=9); continue
        lo, hi = np.percentile(r, [1, 99]); bins = np.linspace(lo, hi if hi > lo else lo + 1, 40)
        ax.hist(r, bins, histtype="step", color="k", density=True, label="full sim.")
        ax.hist(f, bins, histtype="step", color="C1", density=True, label="surrogate"); ax.set_title(nm, fontsize=9)
    axs.flat[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def _pfp_figure(pr, pf, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["trk_score", "nhits", "trk_len", "trk_distance", "trk_llr_pid_score", "trk_range_muon_mom", "trk_mcs_muon_mom",
            "trk_energy_proton", "trk_dir_z", "trk_end_z", "shr_energy_y", "shr_dedx_y", "dx", "dz", "nhits_y", "generation"]
    fig, axs = plt.subplots(4, 4, figsize=(15, 11))
    for ax, nm in zip(axs.flat, show):
        j = NT_PFP_FIELDS.index(nm); r, f = pr[np.isfinite(pr[:, j]), j], pf[np.isfinite(pf[:, j]), j]
        if len(r) == 0:
            continue
        lo, hi = np.percentile(r, [1, 99]); bins = np.linspace(lo, hi if hi > lo else lo + 1, 40)
        log = PFP_KINDS[nm] in ("log", "count") and lo > 0
        if log:
            bins = np.geomspace(max(lo, 1e-3), max(hi, lo * 1.01), 40); ax.set_xscale("log")
        ax.hist(r, bins, histtype="step", color="k", density=True, label="full sim.")
        ax.hist(f, bins, histtype="step", color="C1", density=True, label="surrogate"); ax.set_title(nm, fontsize=9)
    axs.flat[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
