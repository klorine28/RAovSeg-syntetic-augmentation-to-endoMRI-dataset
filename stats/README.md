# Statistical analysis (MIDL 2027 paper)

Per-run ovary Dice on the 8 held-out D2 test patients, and the scripts that compare each arm with the real-only baseline.

| File | What it is |
|---|---|
| `dice_per_subject.csv` | Dice per run (seed) and test patient: real-only baseline (5 seeds), in-domain arms (3 seeds; 8 for `spade_pg_pre8`), cross-domain arms (3 seeds). `_pre` = silenced adversary, before the correction |
| `dice_per_seed.csv` | The same, averaged over the 8 patients (one row per run) |
| `dice_per_subject_g1.csv` | Matched rerun: real-only baseline and SPADE + PatchGAN, 5 seeds each, fixed real-only validation split |
| `effect_sizes.py` | Difference in means with Welch 95% CI, Welch p (uncorrected) and Hedges' g, per arm vs the baseline |
| `permutation_test.py` | Exact two-sided permutation test reassigning whole runs (all 8 patients together) between arm and baseline, plus seed-vs-patient variation |
| `*_output.txt` | Saved outputs of the two scripts |

```
python effect_sizes.py dice_per_seed.csv --baseline real_only
python permutation_test.py dice_per_subject.csv --baseline real_only
python permutation_test.py dice_per_subject_g1.csv --baseline real_only_g1
```

`permutation_test.py` needs only the Python standard library; `effect_sizes.py` needs SciPy.
