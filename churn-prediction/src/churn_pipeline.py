"""
Churn prediction (Kaggle churn-prediction-26-27) - features, LightGBM baseline, submission.

Usage (PowerShell, from the folder that contains this script):
    python churn_pipeline.py --data-dir "C:\\path\\to\\churn-prediction-26-27"

Outputs written to --data-dir (or --out-dir if given):
    submission.csv      id,target  (target = churn probability between 2018-11-20 and 2018-11-30)
    cv_report.txt       validation scores (AUC, log-loss) + feature importance
    oof_train.parquet   out-of-fold predictions on the train panel (for error analysis)

Leakage rules enforced in build_features:
    * a feature for cutoff t only uses events with time < t (strict);
    * pages 'Cancel' and 'Cancellation Confirmation' are removed before any computation;
    * only auth == 'Logged In' events are used (train AND test).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ORIGIN = pd.Timestamp("2018-10-01")          # first day of the logs
TEST_CUTOFF = pd.Timestamp("2018-11-20")     # end of the logs = cutoff for the test
HORIZON = pd.Timedelta(days=10)
TRAIN_CUTOFF_START = "2018-10-08"            # >= 7 days of history
TRAIN_CUTOFF_END = "2018-11-10"              # 10 days of observable future

LOG_COLUMNS = ["userId", "time", "page", "length", "sessionId",
               "level", "gender", "registration", "auth"]
LEAKY_PAGES = ["Cancel", "Cancellation Confirmation"]
PAGE_FEATURES = ["Thumbs Up", "Thumbs Down", "Add to Playlist", "Add Friend",
                 "Roll Advert", "Error", "Help", "Settings", "Save Settings",
                 "Downgrade", "Submit Downgrade", "Upgrade", "Submit Upgrade",
                 "Home", "Logout", "About"]
RECENCY_PAGES = ["NextSong", "Thumbs Down", "Downgrade", "Submit Downgrade",
                 "Error", "Roll Advert"]
MS_PER_HOUR = 3_600_000
RECENCY_CAP_HOURS = 30 * 24                   # recency features capped at 30 days
KEY_SHIFT = 42                               # ts in ms < 2**42 (until year 2109)


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_logs(path_or_paths) -> pd.DataFrame:
    """Load only the useful columns, from one parquet file or several parts."""
    paths = path_or_paths if isinstance(path_or_paths, (list, tuple)) else [path_or_paths]
    parts = [pd.read_parquet(p, columns=LOG_COLUMNS) for p in paths]
    logs = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0].reset_index(drop=True)
    for col in ["page", "level", "gender", "auth"]:
        logs[col] = logs[col].astype("category")
    logs["userId"] = logs["userId"].astype(str)
    return logs


def load_train(data_dir: Path) -> pd.DataFrame:
    full = data_dir / "train.parquet"
    parts = [data_dir / "train_part1.parquet", data_dir / "train_part2.parquet"]
    if full.exists():
        return load_logs(full)
    return load_logs(parts)


# --------------------------------------------------------------------------- #
# Target (same definition as Arnaud's 02_target_construction notebook)
# --------------------------------------------------------------------------- #
def build_train_targets(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per admissible (userId, cutoff_date), target = churn in (t, t+10 days]."""
    churn = (logs.loc[logs["page"] == "Cancellation Confirmation", ["userId", "time"]]
             .groupby("userId", observed=True)["time"].min().rename("churn_date"))
    users = logs.groupby("userId", observed=True)["registration"].first().to_frame()
    users = users.join(churn, how="left").reset_index()
    cutoffs = pd.DataFrame({"cutoff_date": pd.date_range(TRAIN_CUTOFF_START, TRAIN_CUTOFF_END, freq="D")})
    df = users.merge(cutoffs, how="cross")
    keep = (df["cutoff_date"] >= df["registration"]) & (
        df["churn_date"].isna() | (df["cutoff_date"] < df["churn_date"]))
    df = df.loc[keep].reset_index(drop=True)
    df["target"] = ((df["churn_date"] > df["cutoff_date"])
                    & (df["churn_date"] <= df["cutoff_date"] + HORIZON)).astype(np.int8)
    return df[["userId", "cutoff_date", "target"]]


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def _to_ms(values) -> np.ndarray:
    return np.asarray(values, dtype="datetime64[ms]").astype(np.int64)


def build_features(logs: pd.DataFrame, cutoff_dates: pd.DataFrame, cap_recency: bool = True) -> pd.DataFrame:
    """
    logs         : event logs (columns LOG_COLUMNS), train or test.
    cutoff_dates : DataFrame with columns userId, cutoff_date (cutoffs at midnight).
    Returns one row per row of cutoff_dates (same order), with userId, cutoff_date and features.
    Every feature of (u, t) only uses events of u with time < t.
    """
    cut = cutoff_dates[["userId", "cutoff_date"]].reset_index(drop=True).copy()
    cut["userId"] = cut["userId"].astype(str)
    if not (cut["cutoff_date"] == cut["cutoff_date"].dt.normalize()).all():
        raise ValueError("cutoff dates must be at midnight")

    # --- same filtering for train and test -------------------------------- #
    max_cut = cut["cutoff_date"].max()
    keep = (logs["auth"] == "Logged In") & (~logs["page"].isin(LEAKY_PAGES)) & (logs["time"] < max_cut)
    lg = logs.loc[keep, ["userId", "time", "page", "length", "sessionId", "level"]]

    users = pd.Index(pd.unique(pd.concat([cut["userId"], lg["userId"]], ignore_index=True)))
    n_users = len(users)
    n_days = int((max_cut - ORIGIN).days)               # day indices 0 .. n_days-1 are all < max_cut
    u_ev = users.get_indexer(lg["userId"]).astype(np.int64)
    d_ev = ((lg["time"].to_numpy().astype("datetime64[D]")
             - np.datetime64(ORIGIN.date(), "D")).astype(np.int64))
    flat = u_ev * n_days + d_ev
    page = lg["page"].astype(str).to_numpy()
    length = lg["length"].fillna(0.0).to_numpy()
    paid = (lg["level"].astype(str).to_numpy() == "paid")

    # --- daily panel user x day x feature --------------------------------- #
    def daily(weights=None, mask=None) -> np.ndarray:
        f = flat if mask is None else flat[mask]
        w = None if weights is None else (weights if mask is None else weights[mask])
        return np.bincount(f, weights=w, minlength=n_users * n_days).reshape(n_users, n_days)

    is_song = page == "NextSong"
    # session starts: first event of each (user, sessionId)
    first_of_session = ~pd.DataFrame({"u": u_ev, "s": lg["sessionId"].to_numpy()}).duplicated().to_numpy()
    order_check = lg["time"].is_monotonic_increasing
    if not order_check:
        # duplicated() keeps the first occurrence: make sure it is the earliest one
        o = np.argsort(lg["time"].to_numpy(), kind="stable")
        tmp = pd.DataFrame({"u": u_ev[o], "s": lg["sessionId"].to_numpy()[o]})
        first_sorted = ~tmp.duplicated().to_numpy()
        first_of_session = np.empty_like(first_sorted)
        first_of_session[o] = first_sorted

    base_names = ["events", "songs", "listen_hours", "sessions", "paid_events"]
    page_names = [f"n_{slug(p)}" for p in PAGE_FEATURES]
    layers = [daily(), daily(mask=is_song), daily(weights=length / 3600.0),
              daily(mask=first_of_session), daily(mask=paid)]
    layers += [daily(mask=(page == p)) for p in PAGE_FEATURES]
    panel = np.stack(layers, axis=2)                    # (U, D, F)
    active = (panel[:, :, 0] > 0).astype(np.float64)[:, :, None]
    panel = np.concatenate([panel, active], axis=2)
    names = base_names + page_names + ["active_days"]
    del layers, active

    cum = np.zeros((n_users, n_days + 1, panel.shape[2]))
    cum[:, 1:, :] = np.cumsum(panel, axis=1)            # cum[:, d] = sum over days < d
    del panel

    u_c = users.get_indexer(cut["userId"]).astype(np.int64)
    d_c = (cut["cutoff_date"] - ORIGIN).dt.days.to_numpy().astype(np.int64)

    def window(k: int, lag: int = 0) -> np.ndarray:
        """Sum over days [t-k-lag, t-lag) -> (N, F)."""
        hi = np.clip(d_c - lag, 0, n_days)
        lo = np.clip(d_c - lag - k, 0, n_days)
        return cum[u_c, hi, :] - cum[u_c, lo, :]

    # --- per-user static info ---------------------------------------------- #
    info = (logs.loc[logs["userId"].isin(users), ["userId", "registration", "gender"]]
            .drop_duplicates("userId").set_index("userId").reindex(users))
    reg = info["registration"].to_numpy()[u_c]
    reg_day = np.floor((pd.Series(reg) - ORIGIN).dt.total_seconds().to_numpy() / 86400.0)

    out = {"userId": cut["userId"].to_numpy(), "cutoff_date": cut["cutoff_date"].to_numpy()}
    out["tenure_days"] = (cut["cutoff_date"] - pd.Series(reg)).dt.total_seconds().to_numpy() / 86400.0
    out["gender_m"] = (info["gender"].astype(str).to_numpy()[u_c] == "M").astype(np.float64)

    idx = {n: i for i, n in enumerate(names)}
    w = {k: window(k) for k in (1, 7, 14, 30)}
    w_prev7 = window(7, lag=7)

    def observed_days(k: int) -> np.ndarray:
        start = np.maximum.reduce([d_c - k, np.zeros_like(d_c), np.nan_to_num(reg_day, nan=0).astype(np.int64)])
        return np.clip(d_c - start, 1, k).astype(np.float64)

    # intensity: raw sums on 1 and 7 days, per-day rates on 14 and 30 days
    # (rates because early cutoffs / recent registrations do not have 14-30 days of history)
    for n in ["events", "songs", "listen_hours", "sessions", "active_days"]:
        out[f"{n}_1d"] = w[1][:, idx[n]]
        out[f"{n}_7d"] = w[7][:, idx[n]]
        for k in (14, 30):
            out[f"{n}_per_day_{k}d"] = w[k][:, idx[n]] / observed_days(k)
    out["observed_days_30d"] = observed_days(30)
    out["songs_per_session_30d"] = w[30][:, idx["songs"]] / (w[30][:, idx["sessions"]] + 1)

    # trends: last 7 days vs the 7 days before (log ratio, robust to zeros)
    for n in ["events", "songs", "listen_hours", "sessions", "active_days"]:
        out[f"trend_{n}_7v7"] = np.log1p(w[7][:, idx[n]]) - np.log1p(w_prev7[:, idx[n]])
    out["trend_songs_7v30"] = (np.log1p(w[7][:, idx["songs"]] / 7)
                               - np.log1p(w[30][:, idx["songs"]] / observed_days(30)))

    # satisfaction / friction: counts on 7 days, rates per song on 7 and 30 days
    for p in PAGE_FEATURES:
        n = f"n_{slug(p)}"
        out[f"{n}_7d"] = w[7][:, idx[n]]
        out[f"{n}_per_day_30d"] = w[30][:, idx[n]] / observed_days(30)
        out[f"{slug(p)}_per_song_30d"] = w[30][:, idx[n]] / (w[30][:, idx["songs"]] + 1)
    out["thumbs_down_per_song_7d"] = w[7][:, idx["n_thumbs_down"]] / (w[7][:, idx["songs"]] + 1)
    out["paid_share_30d"] = w[30][:, idx["paid_events"]] / (w[30][:, idx["events"]] + 1e-9)
    out["paid_share_30d"] = np.where(w[30][:, idx["events"]] > 0, out["paid_share_30d"], np.nan)

    # --- recency (exact timestamps, strictly before t) --------------------- #
    ts = _to_ms(lg["time"].to_numpy())
    cut_ms = _to_ms(cut["cutoff_date"].to_numpy())
    qkey = (u_c << KEY_SHIFT) + cut_ms

    def last_before(mask: np.ndarray):
        keys = (u_ev[mask] << KEY_SHIFT) + ts[mask]
        order = np.argsort(keys, kind="stable")
        keys_sorted = keys[order]
        pos = np.searchsorted(keys_sorted, qkey, side="left") - 1
        ok = pos >= 0
        pos_c = np.where(ok, pos, 0)
        ok &= (keys_sorted[pos_c] >> KEY_SHIFT) == u_c
        hours = np.where(ok, (cut_ms - (keys_sorted[pos_c] & ((1 << KEY_SHIFT) - 1))) / MS_PER_HOUR, np.nan)
        src = np.flatnonzero(mask)[order][pos_c]       # row in lg of the last event
        return hours, ok, src

    all_mask = np.ones(len(lg), dtype=bool)
    hours, ok, src = last_before(all_mask)
    out["hours_since_last_event"] = hours
    out["level_paid_last"] = np.where(ok, paid[src].astype(np.float64), np.nan)
    out["hours_since_last_session_start"] = last_before(first_of_session)[0]
    for p in RECENCY_PAGES:
        out[f"hours_since_last_{slug(p)}"] = last_before(page == p)[0]

    # ======================================================================= #
    # Group G1 - dissatisfaction relative to activity (7 and 30 days)
    # ======================================================================= #
    out["roll_advert_per_song_7d"] = w[7][:, idx["n_roll_advert"]] / (w[7][:, idx["songs"]] + 1)
    for k in (7, 30):
        out[f"error_per_session_{k}d"] = w[k][:, idx["n_error"]] / (w[k][:, idx["sessions"]] + 1)
        out[f"help_per_session_{k}d"] = w[k][:, idx["n_help"]] / (w[k][:, idx["sessions"]] + 1)
        out[f"thumbs_down_per_up_{k}d"] = w[k][:, idx["n_thumbs_down"]] / (w[k][:, idx["n_thumbs_up"]] + 1)

    # ======================================================================= #
    # Group G2 - time since the last negative event
    # ======================================================================= #
    out["hours_since_last_help"] = last_before(page == "Help")[0]
    negative = np.isin(page, ["Thumbs Down", "Downgrade", "Error", "Help"])
    out["hours_since_last_negative"] = last_before(negative)[0]

    # ======================================================================= #
    # Group G3 - subscription changes
    # ======================================================================= #
    key_all = (u_ev << KEY_SHIFT) + ts
    order_all = np.argsort(key_all, kind="stable")      # events sorted by (user, time)
    u_s, paid_s = u_ev[order_all], paid[order_all]
    same_user_prev = np.r_[False, u_s[1:] == u_s[:-1]]
    prev_paid = np.r_[False, paid_s[:-1]]
    to_free = np.zeros(len(lg), dtype=bool)
    to_paid = np.zeros(len(lg), dtype=bool)
    to_free[order_all] = same_user_prev & prev_paid & ~paid_s
    to_paid[order_all] = same_user_prev & ~prev_paid & paid_s
    out["hours_since_paid_to_free"] = last_before(to_free)[0]
    out["hours_since_free_to_paid"] = last_before(to_paid)[0]
    # number of level switches in the last 30 days (events strictly before t)
    switch_day = daily(mask=(to_free | to_paid))
    cum_sw = np.zeros((n_users, n_days + 1))
    cum_sw[:, 1:] = np.cumsum(switch_day, axis=1)
    lo30 = np.clip(d_c - 30, 0, n_days)
    out["level_switches_30d"] = cum_sw[u_c, d_c] - cum_sw[u_c, lo30]
    del switch_day, cum_sw
    out["downgrade_visits_not_submitted_30d"] = np.clip(
        w[30][:, idx["n_downgrade"]] - w[30][:, idx["n_submit_downgrade"]], 0, None)
    out["submit_downgrade_ever"] = (window(n_days)[:, idx["n_submit_downgrade"]] > 0).astype(np.float64)

    # ======================================================================= #
    # Group G4 - last session before t (only its events before t)
    # ======================================================================= #
    keys_sorted_all = key_all[order_all]
    pos = np.searchsorted(keys_sorted_all, qkey, side="left") - 1
    ok = pos >= 0
    pos_c = np.where(ok, pos, 0)
    ok &= u_s[pos_c] == u_c
    sess_s = lg["sessionId"].to_numpy()[order_all]
    page_s = page[order_all]
    ts_s = ts[order_all]
    # first position (in the sorted array) of each (user, session)
    sess_key = (u_s.astype(np.int64) << 32) + sess_s.astype(np.int64)
    first_pos = pd.Series(np.arange(len(sess_key))).groupby(sess_key).transform("min").to_numpy()
    start = first_pos[pos_c]
    n_in = (pos_c - start + 1).astype(np.float64)

    def cum_count(m: np.ndarray) -> np.ndarray:
        c = np.zeros(len(m) + 1)
        c[1:] = np.cumsum(m)
        return c

    c_td = cum_count(page_s == "Thumbs Down")
    c_ad = cum_count(page_s == "Roll Advert")
    c_song = cum_count(page_s == "NextSong")
    nan = np.nan
    out["last_session_events"] = np.where(ok, n_in, nan)
    out["last_session_hours"] = np.where(ok, (ts_s[pos_c] - ts_s[start]) / MS_PER_HOUR, nan)
    out["last_session_songs"] = np.where(ok, c_song[pos_c + 1] - c_song[start], nan)
    out["last_session_thumbs_down"] = np.where(ok, c_td[pos_c + 1] - c_td[start], nan)
    out["last_session_roll_advert"] = np.where(ok, c_ad[pos_c + 1] - c_ad[start], nan)
    out["last_session_ends_logout"] = np.where(ok, (page_s[pos_c] == "Logout").astype(np.float64), nan)

    feats = pd.DataFrame(out)
    # Recency features are bounded by the start of the logs (2018-10-01): up to 50 days at the test
    # cutoff vs 40 days at the last train cutoff. Cap them at 30 days so train and test are comparable
    # (adversarial AUC 0.773 -> 0.729, CV AUC unchanged; see experiment_cap_recency.py).
    if cap_recency:
        for c in [c for c in feats.columns if c.startswith("hours_since_")]:
            feats[c] = feats[c].fillna(RECENCY_CAP_HOURS).clip(upper=RECENCY_CAP_HOURS)
    return feats


FEATURE_GROUPS = {
    "G1_ratios": ["roll_advert_per_song_7d", "error_per_session_7d", "error_per_session_30d",
                  "help_per_session_7d", "help_per_session_30d",
                  "thumbs_down_per_up_7d", "thumbs_down_per_up_30d"],
    "G2_neg_recency": ["hours_since_last_help", "hours_since_last_negative"],
    "G3_subscription": ["hours_since_paid_to_free", "hours_since_free_to_paid", "level_switches_30d",
                        "downgrade_visits_not_submitted_30d", "submit_downgrade_ever"],
    "G4_last_session": ["last_session_events", "last_session_hours", "last_session_songs",
                        "last_session_thumbs_down", "last_session_roll_advert", "last_session_ends_logout"],
}


def base_columns(df: pd.DataFrame) -> list[str]:
    extra = {c for cols in FEATURE_GROUPS.values() for c in cols}
    return [c for c in feature_columns(df) if c not in extra]


# groups kept after the experiments of 2026-11-30 (see experiments.md): v8 = v1 + G1 + capped recency
SELECTED_GROUPS = ["G1_ratios"]


def model_columns(df: pd.DataFrame) -> list[str]:
    return base_columns(df) + [c for g in SELECTED_GROUPS for c in FEATURE_GROUPS[g]]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("userId", "cutoff_date", "target")]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
LGB_PARAMS = dict(
    objective="binary", learning_rate=0.05, n_estimators=3000, num_leaves=31,
    min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1,
)


def cross_validate(train: pd.DataFrame, feats: list[str], n_splits: int = 5):
    X, y, groups = train[feats], train["target"].to_numpy(), train["userId"].to_numpy()
    oof = np.zeros(len(train))
    best_iters, lines = [], []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        model = lgb.LGBMClassifier(**LGB_PARAMS)
        model.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = model.predict_proba(X.iloc[va], num_iteration=model.best_iteration_)[:, 1]
        best_iters.append(model.best_iteration_)
        lines.append(f"fold {fold}: AUC={roc_auc_score(y[va], oof[va]):.4f} "
                     f"logloss={log_loss(y[va], oof[va]):.4f} best_iter={model.best_iteration_}")
        print(lines[-1], flush=True)
    return oof, best_iters, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    data_dir, out_dir = args.data_dir, (args.out_dir or args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----- train ----------------------------------------------------------- #
    train_logs = load_train(data_dir)
    targets = build_train_targets(train_logs)
    train = build_features(train_logs, targets[["userId", "cutoff_date"]])
    train["target"] = targets["target"].to_numpy()
    del train_logs
    feats = model_columns(train)
    print(f"train panel: {train.shape}, positive rate {train['target'].mean():.4f}, {len(feats)} features")

    report = [f"train rows={len(train)} users={train['userId'].nunique()} "
              f"positive_rate={train['target'].mean():.4f} n_features={len(feats)}"]

    # reference: recency only (no model) and constant prediction
    y = train["target"].to_numpy()
    rec = train["hours_since_last_event"].to_numpy()
    report.append(f"baseline recency-only AUC={roc_auc_score(y, rec):.4f}")
    report.append(f"baseline constant logloss={log_loss(y, np.full(len(y), y.mean())):.4f}")

    oof, best_iters, lines = cross_validate(train, feats)
    report += lines
    report.append(f"LightGBM OOF (all cutoffs): AUC={roc_auc_score(y, oof):.4f} logloss={log_loss(y, oof):.4f}")
    last = (train["cutoff_date"] == pd.Timestamp(TRAIN_CUTOFF_END)).to_numpy()
    report.append(f"LightGBM OOF (cutoff {TRAIN_CUTOFF_END} only, n={last.sum()}): "
                  f"AUC={roc_auc_score(y[last], oof[last]):.4f} logloss={log_loss(y[last], oof[last]):.4f} "
                  f"| recency-only AUC={roc_auc_score(y[last], rec[last]):.4f} "
                  f"| mean pred={oof[last].mean():.4f} vs rate={y[last].mean():.4f}")

    # ----- final model on all train rows ---------------------------------- #
    n_est = int(np.mean(best_iters) * 1.1)
    final = lgb.LGBMClassifier(**{**LGB_PARAMS, "n_estimators": n_est})
    final.fit(train[feats], y)
    imp = pd.Series(final.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    report.append(f"final model n_estimators={n_est}")
    report.append("top 20 features (gain):\n" + (imp.head(20) / imp.sum()).round(4).to_string())
    train.assign(oof=oof)[["userId", "cutoff_date", "target", "oof"]].to_parquet(out_dir / "oof_train.parquet")

    # ----- test ------------------------------------------------------------ #
    sample = pd.read_csv(data_dir / "example_submission.csv", dtype={"id": str})
    test_logs = load_logs(data_dir / "test.parquet")
    test_cut = pd.DataFrame({"userId": sample["id"], "cutoff_date": TEST_CUTOFF})
    test = build_features(test_logs, test_cut)
    del test_logs
    assert feature_columns(test) == feature_columns(train), "train/test feature columns differ"
    pred = final.predict_proba(test[feats])[:, 1]

    sub = pd.DataFrame({"id": sample["id"].to_numpy(), "target": pred})
    assert len(sub) == 2904 and sub["id"].is_unique
    assert set(sub["id"]) == set(sample["id"])
    assert np.isfinite(sub["target"]).all() and sub["target"].between(0, 1).all()
    sub.to_csv(out_dir / "submission.csv", index=False)
    report.append(f"test: {len(sub)} rows, mean predicted prob={pred.mean():.4f}, "
                  f"users without any Logged In event before cutoff={int(test['hours_since_last_event'].isna().sum())}")
    report.append("test vs train(cutoff 2018-11-10) medians, hours_since_last_event: "
                  f"{np.nanmedian(test['hours_since_last_event']):.1f} vs {np.nanmedian(rec[last]):.1f}")

    (out_dir / "cv_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
