#!/usr/bin/env python3
"""
Exact whole-run permutation test: each arm vs the real-only baseline,
plus the subject-vs-seed variation figures.

Every training run (seed) of every arm is scored on the same 8 test patients.
The unit of analysis is the run. Under the null hypothesis that an arm has no
effect, the baseline runs and the arm runs are exchangeable, so whole runs are
reassigned between the two conditions, each run keeping its Dice on all 8
patients (this preserves the correlation of a run's scores across patients).
The statistic is the difference in mean Dice (arm minus baseline), with each
run summarised by its mean over the 8 patients. All C(n_base + n_arm, n_arm)
reassignments are enumerated (e.g. 56 for 5 baseline vs 3 arm runs), and the
two-sided p-value is the share of reassignments, the observed one included,
whose |difference| is at least the observed |difference|.

Input: config,seed,subject,dice (one row per run and patient)
Usage: python permutation_test.py dice_per_subject.csv --baseline real_only
       python permutation_test.py dice_per_subject_g1.csv --baseline real_only_g1
"""
import argparse
import csv
import itertools
import math
from collections import defaultdict


def load(path):
    d = defaultdict(lambda: defaultdict(dict))  # config -> seed -> subject -> dice
    for r in csv.DictReader(open(path)):
        d[r["config"]][r["seed"]][r["subject"]] = float(r["dice"])
    return d


def run_means(runs, subjects):
    return [sum(runs[s][p] for p in subjects) / len(subjects) for s in sorted(runs)]


def joint_perm_test(base, arm):
    subjects = sorted(next(iter(base.values())))
    for runs in (base, arm):
        for s, v in runs.items():
            assert sorted(v) == subjects, "every run must be scored on the same patients"
    mb, ma = run_means(base, subjects), run_means(arm, subjects)
    pool, na = mb + ma, len(ma)
    total = sum(pool)
    obs = sum(ma) / na - sum(mb) / len(mb)
    n_ext = n_all = 0
    for idx in itertools.combinations(range(len(pool)), na):
        sa = sum(pool[i] for i in idx)
        diff = sa / na - (total - sa) / (len(pool) - na)
        n_all += 1
        n_ext += abs(diff) >= abs(obs) - 1e-12
    return obs, n_ext / n_all, n_all


def sd(x):
    x = list(x)
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--baseline", required=True)
    a = ap.parse_args()
    d = load(a.csv)
    base = d[a.baseline]
    print(f"Exact whole-run permutation test vs {a.baseline} (two-sided)")
    print(f"{'config':20s} {'runs':>4s} {'Delta':>8s} {'p':>7s} {'splits':>7s}")
    for cfg in d:
        if cfg == a.baseline:
            continue
        obs, p, n = joint_perm_test(base, d[cfg])
        print(f"{cfg:20s} {len(d[cfg]):4d} {obs:+8.3f} {p:7.3f} {n:7d}")

    print("\nSubject-vs-seed variation")
    print(f"{'config':20s} {'runs':>4s} {'seed SD':>8s}   subject SD within seed: mean [min, max]")
    for cfg, runs in d.items():
        subjects = sorted(next(iter(runs.values())))
        means = run_means(runs, subjects)
        within = [sd(runs[s][p] for p in subjects) for s in sorted(runs)]
        print(f"{cfg:20s} {len(runs):4d} {sd(means):8.3f}   "
              f"{sum(within) / len(within):.3f} [{min(within):.3f}, {max(within):.3f}]")


if __name__ == "__main__":
    main()
