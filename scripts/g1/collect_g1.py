#!/usr/bin/env python
"""Collect G1 rerun results into the effect_sizes.py / permutation_test.py input format.

Reads runs/g1_<arm>_seed<k>/metrics_ov.json (mode "full", per-subject "dsc") and writes
  dice_per_seed_g1.csv     config,seed,dice            (mean over the 8 test patients)
  dice_per_subject_g1.csv  config,seed,subject,dice
with configs real_only_g1 and spade_pg_g1. No statistics are computed here.
Then (your analysis):
  python effect_sizes.py     dice_per_seed_g1.csv    --baseline real_only_g1
  python permutation_test.py dice_per_subject_g1.csv --baseline real_only_g1
Usage: python scripts/g1/collect_g1.py /mnt/parscratch/users/$USER/synth_mri/runs OUTDIR
"""
import csv, json, re, sys
from pathlib import Path

runs, out = Path(sys.argv[1]), Path(sys.argv[2])
name = {"real": "real_only_g1", "spade": "spade_pg_g1"}
per_seed, per_subj = [], []
for p in sorted(runs.glob("g1_*_seed*/metrics_ov.json")):
    arm, seed = re.match(r"g1_(\w+?)_seed(\d+)", p.parent.name).groups()
    recs = json.loads(p.read_text())["per_subject"]["full"]
    assert len(recs) == 8, (p, len(recs))
    for r in recs:
        per_subj.append((name[arm], seed, r["subject"], r["dsc"]))
    per_seed.append((name[arm], seed, sum(r["dsc"] for r in recs) / len(recs)))
out.mkdir(parents=True, exist_ok=True)
with open(out / "dice_per_seed_g1.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "seed", "dice"]); w.writerows(per_seed)
with open(out / "dice_per_subject_g1.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "seed", "subject", "dice"]); w.writerows(per_subj)
print(f"{len(per_seed)} runs collected -> {out}")
