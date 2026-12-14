# The surrogate on the PeLEE NTuples

The open HDF5 files stop at Pandora's pattern recognition, which is a fine place to start but not where analyses live.
The PeLEE NTuples (searchingfornues) carry everything after it: track fits, momenta, calorimetry, PID, showers, plus
the generator's final-state particles with full momenta. This path trains the same two-stage model on them and puts it
through the nu_mu CC selection of xsec_analyzer's `CC1muNp0pi`. The open-data path (`xsum/data`,
`scripts/train/train_event.py`) is untouched and still works, which makes it a handy cross-check.

The NTuples are MicroBooNE collaboration data: they live under `data/` (ignored by git) and never get committed, and
neither does anything derived from them event by event.

## Steps

```bash
# 1. ROOT -> Parquet (every branch of nuselection/NeutrinoSelectionFilter, plus the SubRun tree for the POT)
python scripts/curate/slim_ntuple.py data/ntuple/run1 overlay_peleeTuple_..._part1.root overlay_peleeTuple_..._part2.root

# 2. Are these the open-sample events? (needs the open file(s) slimmed with scripts/curate/slim.py)
python scripts/evaluate/match_open_sample.py --ntuple data/ntuple/run1 --open data/slim/BNB_All_NoWire_00

# 3. Train and validate (both stages, then the cut-flow on the test split); on Perlmutter use
#    scripts/nersc/train_ntuple.sh instead
python scripts/train/train_ntuple.py reports/nt --stems data/ntuple/run1

# tests of the reader against a converted sample
XSUM_NTUPLE_SAMPLE=data/ntuple/run1 python -m pytest -q tests/test_ntuple.py
```

Outputs: `reports/nt/event/`, `reports/nt/pfp/` (models), `reports/nt/eval/metrics.json` and
`reports/nt/eval/figures/` (`cutflow_numu_cc.png`, `event_marginals.png`, `pfp_marginals.png`). The cut-flow plot is
the one to look at first.

## What the model sees

| | |
|---|---|
| Input | the final-state particles `mc_*` (neutrinos dropped): class, kinetic energy, direction; the true vertex |
| Flags | slice found (`nslice == 1`); matched = neutrino-dominated slice (`nu_purity_from_pfp > 0.5`); nu_e hypothesis (`slpdg == 12`); flash |
| Event vector (16) | vertex residual for a matched slice, absolute vertex for a cosmic-dominated one; topological score, flash-match score, flash PE/y/z/time, CosmicIP, contained fraction, reconstructed neutrino and slice energies |
| PFParticles (59 raw, ~75 model columns) | generation, track score, hits per plane, start offset; the track-fit block (length, start, end, direction, range and MCS momentum, proton and muon energy, LLR PID and chi2 per plane, dE/dx, hits) and the shower-fit block (energy and dE/dx per plane, start, distance, angles, track-fit dE/dx, PID, Moliere radius), each with a presence flag; columns that can fail inside a block get their own validity flag |

## Exact values and cosmic slices

Two things a flow can't do well are handled outside it:

- **Exact values** (atoms). CosmicIP = 9999, a contained fraction of exactly 0 or 1, the MCS fit's 15 GeV cap, an LLR of
  exactly 0, a shower energy of exactly 0: bookkeeping values that a flow can only approximate and a classifier spots at
  once. Any exact value holding at least 1% of a column gets its own flag, found from the data when the transform is
  fitted, and is written back exactly. The training log lists them (`event atoms`, `PFParticle atoms`).
- **Cosmic-dominated slices** are not generated. Their whole record (vertex, scores, PFParticles) is drawn from real
  training-split cosmic slices on the same side of the active-volume boundary, as the open-sample technote designed and
  as XSuM-MINERvA draws its dead-time variable. That keeps the cosmic vertices piled up on the detector walls, outside
  the fiducial volume, which a flow smears inward. `--no-pool` switches it off for comparison.

The evaluation reports, besides the overall closure, a single-variable classifier AUC for every column
(`auc_by_variable_event`, `auc_by_variable_pfp` in `metrics.json`; the training log prints the worst eight), and both
sides of every classifier pass through the same transform.

A statistics curve: `N_EVENTS=200000 OUT=reports/nt_200k sbatch -A <project>_g scripts/nersc/train_ntuple.sh`.

## Validation beyond one training

Every evaluation also writes `samples.npz`: per test event, the cut-flow flags and the selected muon (length, angle,
momentum by range or MCS, containment) and multiplicities, for full simulation and the surrogate, plus the truth (the
muon, the number of visible charged particles). Three scripts build on it:

```bash
# response to the truth: muon momentum and angle, efficiency against the true muon, PFParticle multiplicity
python scripts/evaluate/ntuple_figures.py reports/nt/eval

# the ensemble: independent trainings (SEED=1,2,3 in train_ntuple.sh) on the same test events; band, pulls, chi2
python scripts/evaluate/ntuple_ensemble.py --members reports/nt reports/nt_s1 reports/nt_s2 reports/nt_s3 --out reports/ensemble

# generalisation: a model trained without MEC (HOLDOUT=10), both models evaluated on MEC test events (EVAL_INT=10)
python scripts/evaluate/ntuple_holdout.py --full reports/nt --holdout reports/nt_hold_mec --sub eval_int10 --out reports/holdout_mec
```

## Surrogate events in the PeLEE format

`scripts/infer/surrogate_to_pelee.py` runs the surrogate on NTuple events and writes them with every branch of the
NTuple, in its names and types (which branches are generated, copied from the input event, or left at the missing-value
marker: `xsum/ntuple/pelee.py`). With `--real` it also writes the same events as full simulation, the twin to compare
against. xsec_analyzer binds `std::vector` branches, which uproot can't write, so a ROOT macro finishes the job:

```bash
python scripts/infer/surrogate_to_pelee.py reports/nt/pfp/model.pt twin/run1_test --stems data/ntuple/run1 --split test --real
root -l -b -q 'scripts/infer/pelee_vectors.C("twin/run1_test.surrogate.counted.root", "twin/run1_test.surrogate.root")'
root -l -b -q 'scripts/infer/pelee_vectors.C("twin/run1_test.real.counted.root", "twin/run1_test.real.root")'
bin/ProcessNTuples twin/run1_test.surrogate.root MC CC1muNp0pi out_surrogate.root      # in xsec_analyzer, unchanged
```

Checked on 2,000 events: the real twin comes back branch for branch identical to the NTuple, xsec_analyzer's
ProcessNTuples runs on both files, and its nu_mu CC stage selects exactly the events this repository's cut-flow does.

## Known quirks of the trimmed Run 1 overlay NTuples

Worth knowing before they cost anyone an afternoon:

- `swtrig` holds uninitialised memory rather than 0/1, so the converter drops it.
- `shr_openangle_v` is either zero or up to 1e29, never a physical angle, so it is not used.
- Missing values come in several flavours: -3.4e38, +-inf, INT_MIN, or -1 for a failed MCS or calorimetric fit. The
  reader turns all of them into NaN.
- `reco_nu_vtx_sce_*` is already corrected back to true coordinates: compare it with `true_nu_vtx_*`, not
  `true_nu_vtx_sce_*`.
- No `ppfx_cv` and no systematic weights in these files; `weightSpline` and `weightTune` are kept.
