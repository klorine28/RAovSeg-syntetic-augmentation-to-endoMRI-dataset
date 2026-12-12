#!/usr/bin/env python
"""Build the fixed patient-level split JSON for the G1 matched-pair rerun.

Design (Neda 19 Nov; Lorenzo 19 Nov): one fixed split of the 30 development
patients, shared by both arms and every seed; validation = real patients only;
a synthetic volume trains only if its source patient is not in the validation
fold. The 8 test patients are untouched (preprocess.py's Random(42) split).

Inputs
  --preprocess-manifest  processed/manifest.csv from any real-only preprocess run
                         (rows with split == train_val and a non-D2-9 ID = the 30)
  --synth-manifest       synth_volumes/exp1c_spade_fixed/manifest.json
Choices (Lorenzo decides)
  --design single|nested single: one split for both networks (--n-val patients)
                         nested: ResClass 18/12 and AttUSeg 24/6, AttUSeg val inside ResClass val
  --seed                 seed for np.random.RandomState over the sorted 30 IDs
  --n-val                single design only (default 6, i.e. 24/6)
  --drop-outside-pool    drop synthetic volumes whose source is not one of the 30
                         (the 5 endometrioma-positive patients)
"""
import argparse, csv, json, datetime as dt
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--preprocess-manifest", type=Path, required=True)
ap.add_argument("--synth-manifest", type=Path, required=True)
ap.add_argument("--design", choices=["single", "nested"], required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n-val", type=int, default=6)
ap.add_argument("--drop-outside-pool", action="store_true")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

rows = list(csv.DictReader(a.preprocess_manifest.open()))
dev = sorted(r["subject_id"] for r in rows
             if r.get("split") == "train_val" and not r["subject_id"].startswith("D2-9"))
test = sorted(r["subject_id"] for r in rows if r.get("split") == "test")
assert len(dev) == 30 and len(test) == 8, (len(dev), len(test))

perm = [dev[i] for i in np.random.RandomState(a.seed).permutation(len(dev))]
if a.design == "single":
    n_tr = len(dev) - a.n_val
    nets = {k: {"train": sorted(perm[:n_tr]), "val": sorted(perm[n_tr:])}
            for k in ("resclass", "attuseg")}
else:  # same permutation, so AttUSeg's 6 val patients sit inside ResClass's 12
    nets = {"resclass": {"train": sorted(perm[:18]), "val": sorted(perm[18:])},
            "attuseg": {"train": sorted(perm[:24]), "val": sorted(perm[24:])}}

man = json.loads(a.synth_manifest.read_text())
src = {s["synth_subject_id"]: s["source_subject_id"] for s in man["subjects"]}
assert not set(src.values()) & set(test), "a synthetic source is a test patient"
val_union = set(nets["resclass"]["val"]) | set(nets["attuseg"]["val"])
synth_train, dropped = [], {}
for sid, s in sorted(src.items()):
    if a.drop_outside_pool and s not in dev:
        dropped[sid] = f"{s}: outside the 30 (endometrioma-positive pool patient)"
    elif s in val_union:
        dropped[sid] = f"{s}: validation patient"
    else:
        synth_train.append(sid)
# Under the nested design a volume from a ResClass-only val patient is dropped for
# both networks (simplest rule; split_file.py would also allow it per network).

out = {
    "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    "design": a.design, "seed": a.seed, "rng": "numpy.random.RandomState(seed).permutation over sorted IDs",
    "dev_patients": dev, "test_patients": test,
    **nets,
    "synthetic": {"variant_manifest": str(a.synth_manifest), "source_map": src,
                  "train": synth_train, "dropped": dropped,
                  "drop_outside_pool": a.drop_outside_pool},
}
a.out.write_text(json.dumps(out, indent=1))
for k in ("resclass", "attuseg"):
    print(f"{k}: train {len(nets[k]['train'])} real, val {nets[k]['val']}")
print(f"synthetic: {len(synth_train)} kept of {len(src)}; dropped {dropped}")
