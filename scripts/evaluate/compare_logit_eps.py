#!/usr/bin/env python
"""Side by side: event-stage runs that differ only in --logit-eps (scripts/nersc/scan_logit_eps.sh).

    python scripts/evaluate/compare_logit_eps.py reports/eps/*

The columns to watch are the two logit ones. Classifier AUCs: 0.5 means the surrogate can't be told apart. W1 is in
physical units, since model-space W1 changes with eps by construction and so can't be compared across runs.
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
    rows.append((M.get("logit_eps", float("nan")), M.get("eval_split", "?"), M["classifier_auc_marginal"],
                 M["classifier_auc_conditional"], a["logit_nu_score"], a["logit_flash_time"], max(a.values()),
                 r["nu_score"]["w1"], r["flash_time"]["w1"], d))
rows.sort()
print(f"{'eps':>8} {'split':>5} {'AUC marg':>8} {'AUC cond':>8} {'AUC nu':>7} {'AUC t':>7} {'AUC max':>7} {'W1 nu':>7} {'W1 t/us':>7}  run")
for e, s, am, ac, an, at, mx, wn, wt, d in rows:
    print(f"{e:8.0e} {s:>5} {am:8.3f} {ac:8.3f} {an:7.3f} {at:7.3f} {mx:7.3f} {wn:7.4f} {wt:7.4f}  {d}")
