#!/usr/bin/env python
"""Side by side: event-stage runs that differ in --logit-eps, --flash-window or --seed (scripts/nersc/scan_logit_eps.sh).

    python scripts/evaluate/compare_logit_eps.py reports/eps/*

The columns to watch are the two logit ones. Classifier AUCs: 0.5 means the surrogate can't be told apart. W1 is in
physical units, since model-space W1 changes with the transform by construction and so can't be compared across runs.
"""
import json
import pathlib
import sys

rows = []
for d in sys.argv[1:]:
    f = pathlib.Path(d) / "metrics.json"
    if not f.exists():
        print(f"{d}: no metrics.json yet"); continue
    M = json.loads(f.read_text())
    a = M["classifier_auc_by_variable"]; r = M["event_raw"]
    fw = M.get("flash_window", ["fixed", 3.0, 5.0])
    win = "fixed" if fw[0] == "fixed" else f"{fw[1]:.2f}-{fw[2]:.2f}"
    rows.append((M.get("logit_eps", float("nan")), win, M.get("eval_split", "?"), M["classifier_auc_marginal"],
                 M["classifier_auc_conditional"], a["logit_nu_score"], a["logit_flash_time"], max(a.values()),
                 r["nu_score"]["w1"], r["flash_time"]["w1"], d))
rows.sort(key=lambda x: (x[0], x[1], x[-1]))
head = ["eps", "window", "split", "AUC marg", "AUC cond", "AUC nu", "AUC t", "AUC max", "W1 nu", "W1 t/us"]
print(f"{head[0]:>8} {head[1]:>9} {head[2]:>5} {head[3]:>8} {head[4]:>8} {head[5]:>7} {head[6]:>7} {head[7]:>7} "
      f"{head[8]:>7} {head[9]:>7}  run")
for e, w, s, am, ac, an, at, mx, wn, wt, d in rows:
    print(f"{e:8.0e} {w:>9} {s:>5} {am:8.3f} {ac:8.3f} {an:7.3f} {at:7.3f} {mx:7.3f} {wn:7.4f} {wt:7.4f}  {d}")
