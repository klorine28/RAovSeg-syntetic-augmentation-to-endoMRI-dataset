"""Fixed patient-level train/val split read from a JSON file (G1 matched-pair rerun).

Used by train_resclass.py and train_attuseg.py when --split-file is given.
Without --split-file both scripts keep their original seed-dependent split.

JSON layout (written by scripts/g1/build_g1_split.py):
{
  "resclass": {"train": [real IDs], "val": [real IDs]},
  "attuseg":  {"train": [real IDs], "val": [real IDs]},
  "synthetic": {
      "source_map": {"D2-900": "D2-001", ...},   # synthetic ID -> source patient
      "train":      ["D2-900", ...]               # synthetic IDs allowed in training
  }
}
Rules enforced here (independently of the builder):
  - validation holds real patients only (no D2-9XX);
  - train and val do not overlap;
  - every real subject directory in --data-dir is listed in train or val;
  - a synthetic volume trains only if listed in synthetic.train, and its source
    patient is not in this network's validation fold;
  - synthetic directories not listed are left out (and printed).
"""

import json
from pathlib import Path


def is_synthetic(sid: str) -> bool:
    return sid.startswith("D2-9")


def subjects_from_split_file(split_file: Path, data_dir: Path, network: str):
    """Return (train_subjects, val_subjects) for `network` ("resclass" | "attuseg")."""
    spec = json.loads(Path(split_file).read_text())
    if network not in spec:
        raise KeyError(f"{split_file} has no '{network}' entry")
    real_train = list(spec[network]["train"])
    val = list(spec[network]["val"])
    synth = spec.get("synthetic", {})
    synth_train = list(synth.get("train", []))
    source_map = synth.get("source_map", {})

    on_disk = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    real_on_disk = [s for s in on_disk if not is_synthetic(s)]
    synth_on_disk = [s for s in on_disk if is_synthetic(s)]

    # Validation: real patients only, no overlap with train.
    bad_val = [s for s in val if is_synthetic(s)]
    if bad_val:
        raise ValueError(f"synthetic IDs in validation: {bad_val}")
    overlap = set(real_train) & set(val)
    if overlap:
        raise ValueError(f"train/val overlap: {sorted(overlap)}")

    # Every real subject on disk must be assigned, and every listed one must exist.
    unassigned = [s for s in real_on_disk if s not in real_train and s not in val]
    if unassigned:
        raise ValueError(f"real subjects in {data_dir} not in the split file: {unassigned}")
    missing = [s for s in real_train + val if s not in real_on_disk]
    if missing:
        raise FileNotFoundError(f"split-file subjects not found in {data_dir}: {missing}")

    # Synthetic volumes: keep only listed ones whose source is not a val patient.
    kept, left_out = [], []
    for s in synth_on_disk:
        src = source_map.get(s)
        if s in synth_train and src is not None and src not in val:
            kept.append(s)
        else:
            left_out.append(f"{s}<-{src}")
    if synth_on_disk:
        absent = [s for s in synth_train if s not in synth_on_disk]
        if absent:
            raise FileNotFoundError(
                f"split file lists synthetic volumes missing from {data_dir}: {absent}")
    leaked = [s for s in kept if source_map[s] in val]
    assert not leaked, leaked  # defensive; excluded above

    print(f"[split-file] {split_file} ({network}): real train {len(real_train)}, "
          f"val {len(val)}, synthetic kept {len(kept)} of {len(synth_on_disk)} on disk")
    if left_out:
        print(f"[split-file] synthetic left out: {left_out}")
    return real_train + kept, val
