"""
Leakage test for build_features: features computed with the full logs must be identical
to features computed with logs truncated strictly before each cutoff.

Usage: python check_no_leakage.py --data-dir "C:\\path\\to\\churn-prediction-26-27"
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn_pipeline import build_features, build_train_targets, load_train

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
ap.add_argument("--n-users", type=int, default=500)
args = ap.parse_args()

logs = load_train(args.data_dir)
rng = np.random.default_rng(0)
users = rng.choice(logs["userId"].unique(), size=args.n_users, replace=False)
logs = logs[logs["userId"].isin(users)].reset_index(drop=True)
targets = build_train_targets(logs)

checked = 0
for t in pd.to_datetime(["2018-10-08", "2018-10-20", "2018-11-01", "2018-11-10"]):
    before = logs[logs["time"] < t]
    # registration / gender are static profile info: keep users that have at least one
    # event before t so that the truncated logs still carry them
    cut = targets.loc[(targets["cutoff_date"] == t) & targets["userId"].isin(before["userId"]),
                      ["userId", "cutoff_date"]].reset_index(drop=True)
    full = build_features(logs, cut)
    trunc = build_features(before, cut)
    pd.testing.assert_frame_equal(full, trunc, check_exact=False, rtol=1e-9)
    checked += len(cut)
print(f"OK: {checked} (user, cutoff) rows identical with and without post-cutoff events")
