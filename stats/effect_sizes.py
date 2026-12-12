#!/usr/bin/env python3
"""
Effect sizes for AIME Table 1: each arm vs the real-only baseline.

Input: a CSV with one row per (config, seed), column names:
    config,seed,dice
where `dice` is that seed's MEAN ovary Dice over the 8 test subjects
(full pipeline). If you only have per-subject rows, use --per-subject and
supply columns config,seed,subject,dice; the script averages per seed.

Usage:
    python effect_sizes.py results.csv --baseline real_only
    python effect_sizes.py per_subject.csv --per-subject --baseline real_only

Output per arm: n, mean +/- SD, Delta = arm - baseline, Welch 95% CI of
Delta, Welch p, Hedges' g (pooled SD, small-sample corrected).
Sanity check: p should match dissertation Table 4.14
(0.70, 0.30, 0.75, 0.98, 0.79, 0.76).
"""
import argparse
import csv
import math
from collections import defaultdict

from scipy import stats


def load(path, per_subject):
    rows = list(csv.DictReader(open(path)))
    if not per_subject:
        out = defaultdict(list)
        for r in rows:
            out[r["config"]].append(float(r["dice"]))
        return out
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[r["config"]][r["seed"]].append(float(r["dice"]))
    out = {}
    for cfg, seeds in acc.items():
        for s, v in seeds.items():
            if len(v) != 8:
                print(f"WARNING: {cfg} seed {s} has {len(v)} subjects, expected 8")
        out[cfg] = [sum(v) / len(v) for v in seeds.values()]
    return out


def mean_sd(x):
    n = len(x)
    m = sum(x) / n
    sd = math.sqrt(sum((a - m) ** 2 for a in x) / (n - 1))
    return m, sd


def compare(arm, base):
    m1, s1 = mean_sd(arm)
    m0, s0 = mean_sd(base)
    n1, n0 = len(arm), len(base)
    d = m1 - m0
    v1, v0 = s1**2 / n1, s0**2 / n0
    se = math.sqrt(v1 + v0)
    df = (v1 + v0) ** 2 / (v1**2 / (n1 - 1) + v0**2 / (n0 - 1))
    tcrit = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(d / se), df)
    sp = math.sqrt(((n1 - 1) * s1**2 + (n0 - 1) * s0**2) / (n1 + n0 - 2))
    g = d / sp * (1 - 3 / (4 * (n1 + n0) - 9))
    return dict(n=n1, mean=m1, sd=s1, d=d, lo=d - tcrit * se, hi=d + tcrit * se,
                p=p, g=g, df=df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--baseline", required=True, help="config name of the real-only baseline")
    ap.add_argument("--per-subject", action="store_true")
    a = ap.parse_args()
    data = load(a.csv, a.per_subject)
    base = data[a.baseline]
    m0, s0 = mean_sd(base)
    print(f"{'config':32s} n   Dice            Delta   95% CI of Delta      g      p")
    print(f"{a.baseline:32s} {len(base)}   {m0:.3f} +/- {s0:.3f}")
    for cfg, x in data.items():
        if cfg == a.baseline:
            continue
        r = compare(x, base)
        print(f"{cfg:32s} {r['n']}   {r['mean']:.3f} +/- {r['sd']:.3f}   "
              f"{r['d']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]   {r['g']:+.2f}  {r['p']:.2f}")


if __name__ == "__main__":
    main()
