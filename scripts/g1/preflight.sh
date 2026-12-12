#!/bin/bash
# G1 preflight: READ-ONLY checks on a Stanage login node. Writes nothing.
#   bash scripts/g1/preflight.sh
ROOT=/mnt/parscratch/users/$USER/synth_mri
ok(){ echo "  OK   $*"; }; bad(){ echo "  MISSING  $*"; }
echo "user $USER on $(hostname), $(date)"
[ -d $ROOT ] && ok "$ROOT" || bad "$ROOT (whole project area)"
[ -f $ROOT/EndometriosisDataset/src/RaovSeg_recreation/preprocess.py ] && ok "code ($(git -C $ROOT/EndometriosisDataset rev-parse --short HEAD 2>/dev/null || echo not a git checkout))" || bad "code (src/RaovSeg_recreation)"
n=$(ls -d $ROOT/EndometriosisDataset/UT-EndoMRI/D2_TCPW/D2-* 2>/dev/null | wc -l); [ "$n" = 73 ] && ok "D2_TCPW: $n subjects" || bad "D2_TCPW: $n subjects (expect 73)"
n=$(ls -d $ROOT/synth_volumes/exp1c_spade_fixed/D2-9* 2>/dev/null | wc -l); [ "$n" = 32 ] && ok "exp1c_spade_fixed: $n volumes" || bad "exp1c_spade_fixed: $n volumes (expect 32)"
[ -f $ROOT/synth_volumes/exp1c_spade_fixed/manifest.json ] && ok "synth manifest.json" || bad "synth manifest.json"
[ -f $ROOT/runs/raovseg_real_only_seed0/processed/manifest.csv ] && ok "real-only preprocess manifest (for build_g1_split.py)" || bad "real-only preprocess manifest"
[ -d /mnt/parscratch/users/$USER/anaconda/.envs/synth_mri ] && ok "conda env synth_mri" || bad "conda env synth_mri (/mnt/parscratch/users/$USER/anaconda/.envs)"
for f in split_file.py train_resclass.py train_attuseg.py; do
  grep -q 'split_file\|split-file' $ROOT/EndometriosisDataset/src/RaovSeg_recreation/$f 2>/dev/null && ok "G1 change in $f" || bad "G1 change in $f"
done
du -sh $ROOT 2>/dev/null | sed 's/^/  size: /'
sacct -u $USER --starttime=2026-08-01 --format=JobID,JobName%20,State,Elapsed -X 2>/dev/null | tail -5
