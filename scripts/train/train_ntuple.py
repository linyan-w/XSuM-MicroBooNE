#!/usr/bin/env python
"""The surrogate on the PeLEE NTuples, start to finish: event stage, PFParticle stage (event stage frozen), then the
nu_mu CC cut-flow. Each step is skipped when its output exists, so a job that runs out of wall-clock time can just be
resubmitted.

    python scripts/train/train_ntuple.py reports/nt --stems data/ntuple/run1_part1 data/ntuple/run1_part2
    python scripts/train/train_ntuple.py reports/nt_smoke --stems data/ntuple/sample --epochs-event 20 --epochs-pfp 40 \
        --device cpu --bs 128 --steps 16 --eval-split all          # a small sample: checks the chain, not the physics
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from xsum.ntuple.train import evaluate, train_event, train_pfp  # noqa: E402
from xsum.ntuple.transform import DEFAULT_QUANTILE_EVENT  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out_dir"); ap.add_argument("--stems", nargs="+", required=True)
ap.add_argument("--epochs-event", type=int, default=30); ap.add_argument("--epochs-pfp", type=int, default=120)
ap.add_argument("--bs", type=int, default=512); ap.add_argument("--device", default="cuda"); ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--steps", type=int, default=64); ap.add_argument("--eval-split", default="test", choices=["test", "val", "all"])
ap.add_argument("--d-model", type=int, default=128); ap.add_argument("--n-layers", type=int, default=4)
ap.add_argument("--flow-hidden", type=int, default=512); ap.add_argument("--flow-layers", type=int, default=4)
ap.add_argument("--pfp-layers", type=int, default=3); ap.add_argument("--n-events", type=int, default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-pool", action="store_true", help="generate cosmic-dominated slices with the flows instead of drawing them from the real pool")
ap.add_argument("--holdout-interaction", type=int, nargs="*", default=None,
                help="GENIE interaction codes kept out of training and validation (10 = MEC): the generalisation test")
ap.add_argument("--quantile-event", default=",".join(DEFAULT_QUANTILE_EVENT),
                help="event columns given a quantile (empirical CDF) transform: names, comma-separated, 'all' or 'none'")
ap.add_argument("--quantile-pfp", default="none", help="the same for PFParticle columns (default none)")
ap.add_argument("--no-tok-physics", action="store_true",
                help="leave out each true particle's expected range and distance to the wall (the ablation: the encoder sees kinetic energy and direction only)")
ap.add_argument("--finetune-encoder", action="store_true",
                help="keep training the encoder (and the event heads) in the PFParticle stage instead of freezing them")
ap.add_argument("--no-geometry", action="store_true",
                help="generate track lengths and end points directly instead of in wall coordinates (the ablation)")
ap.add_argument("--eval-interaction", type=int, nargs="*", default=None,
                help="evaluate on events of these interaction codes only (writes eval_int<codes>/)")
a = ap.parse_args()
out = pathlib.Path(a.out_dir)
ev, pf = out / "event" / "model.pt", out / "pfp" / "model.pt"
if not ev.exists():
    train_event(a.stems, out / "event", a.epochs_event, a.bs, seed=a.seed, device=a.device, d_model=a.d_model, n_layers=a.n_layers,
                flow_hidden=a.flow_hidden, flow_layers=a.flow_layers, workers=a.workers, n_events=a.n_events,
                holdout=a.holdout_interaction, quantile=a.quantile_event, tok_physics=not a.no_tok_physics)
if not pf.exists():
    train_pfp(a.stems, out / "pfp", ev, a.epochs_pfp, a.bs, seed=a.seed, device=a.device, pfp_layers=a.pfp_layers, workers=a.workers,
              n_events=a.n_events, quantile=a.quantile_pfp, geometry=not a.no_geometry, only_pfp=not a.finetune_encoder)
ev_dir = out / ("eval" + ("_int" + "_".join(map(str, a.eval_interaction)) if a.eval_interaction else ""))
M = evaluate(pf, a.stems, ev_dir, a.device, a.steps, a.seed, a.eval_split, a.bs, a.n_events, pool=not a.no_pool,
             interaction=a.eval_interaction)
print(json.dumps({"rates": M["rates"], "auc_slice": M["flags"]["slice"]["auc"], "classifier_auc_event": M["classifier_auc_event"],
                  "classifier_auc_pfp": M.get("classifier_auc_pfp"),
                  "pfp_summary_closure": {k: v for k, v in M.get("closure_pfp_summary", {}).items() if k != "by_summary"}},
                 indent=1, default=float))
for r_f, r_s in zip(M["cutflow"]["full_sim"], M["cutflow"]["surrogate"]):
    print(f"  {r_f['cut']:20s} efficiency {r_f['efficiency']:.3f} vs {r_s['efficiency']:.3f}   purity {r_f['purity']:.3f} vs {r_s['purity']:.3f}")
for key in ("auc_by_variable_event", "auc_by_variable_pfp"):
    worst = sorted(M.get(key, {}).items(), key=lambda kv: -kv[1])[:8]
    print(f"{key} (worst 8): " + ", ".join(f"{k} {v:.3f}" for k, v in worst))
print(f"figures: {ev_dir / 'figures'}")
