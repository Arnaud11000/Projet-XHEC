import pandas as pd
import numpy as np

#This is a factorisation of all the transformations we applied to 
#our training dataset. The goal here is to be able to use those 
#functions on the test dataset afterwards.

#This function aims at building df_daily, which we abundantly used
#to create and merge our features to df_target.

def build_daily_panel(path, start_date, end_date):

    df = pd.read_parquet(
        path,
        columns=["userId", "time", "length", "page", "sessionId"]
    )

    df["day"] = df["time"].dt.normalize()

    # Listening time
    df_length = df.groupby(["userId", "day"])["length"].sum().reset_index()

    # Number of sessions
    df_sessions = df.groupby(["userId", "day"])["sessionId"].nunique().reset_index()
    df_sessions = df_sessions.rename(columns={"sessionId": "n_sessions"})

    # Event counts
    events = {
        "next_song": "NextSong",
        "thumbs_down": "Thumbs Down",
        "thumbs_up": "Thumbs Up",
        "downgrade": "Downgrade",
        "advertising": "Roll Advert",
        "playlist_addition": "Add to Playlist",
        "friend_added": "Add Friend",
        "error": "Error"
    }

    for col, page in events.items():
        df[col] = (df["page"] == page).astype("int8")

    df_counts = (
        df.groupby(["userId", "day"])[list(events.keys())]
        .sum()
        .reset_index()
    )

    # Complete daily panel
    users = df[["userId"]].drop_duplicates()

    days = pd.DataFrame({
        "day": pd.date_range(start_date, end_date)
    })

    df_daily = users.merge(days, how="cross")

    df_daily = df_daily.merge(
        df_length, on=["userId", "day"], how="left"
    )

    df_daily = df_daily.merge(
        df_sessions, on=["userId", "day"], how="left"
    )

    df_daily = df_daily.merge(
        df_counts, on=["userId", "day"], how="left"
    )

    df_daily = df_daily.fillna(0)

    df_daily = df_daily.sort_values(
        ["userId", "day"]
    ).reset_index(drop=True)

    return df_daily


#We used the rolling thing so many times, in order to create our
#features that used the 7 preceding days of the cutoff_date.
#But here, the cutoff_date will be single : it will only be the
#20th of november !

def rolling_sum(df_daily, column, window=7):

    return (
        df_daily.groupby("userId")[column]
        .rolling(window)
        .sum()
        .groupby(level=0)
        .shift(1)
        .reset_index(level=0, drop=True)
    )

def compute_features(df_daily):

    epsilon = 1e-8

    # Average listening time
    df_daily["avg_length_7d"] = (
        rolling_sum(df_daily, "length") / 7
    )

    # Average number of sessions
    df_daily["avg_sessions_7d"] = (
        rolling_sum(df_daily, "n_sessions") / 7
    )

    # Number of songs
    next_song_7d = rolling_sum(df_daily, "next_song")

    # Thumbs down
    df_daily["thumbs_down_ratio_7d"] = (
        rolling_sum(df_daily, "thumbs_down")
        / (next_song_7d + epsilon)
    )

    # Thumbs up
    df_daily["thumbs_up_ratio_7d"] = (
        rolling_sum(df_daily, "thumbs_up")
        / next_song_7d.replace(0, 1)
    )

    # Downgrade
    df_daily["downgrade_per_song_7d"] = (
        rolling_sum(df_daily, "downgrade")
        / next_song_7d.replace(0, 1)
    )

    # Advertising
    df_daily["ads_per_song_7d"] = (
        rolling_sum(df_daily, "advertising")
        / next_song_7d.replace(0, 1)
    )

    # Playlist additions
    df_daily["playlist_additions_per_song_7d"] = (
        rolling_sum(df_daily, "playlist_addition")
        / next_song_7d.replace(0, 1)
    )

    # Friends added
    df_daily["friends_added_per_song_7d"] = (
        rolling_sum(df_daily, "friend_added")
        / next_song_7d.replace(0, 1)
    )

    # Errors per session
    df_daily["errors_per_session_7d"] = (
        rolling_sum(df_daily, "error")
        / rolling_sum(df_daily, "n_sessions").replace(0, 1)
    )

    return df_daily


FEATURES = [
    "avg_length_7d",
    "avg_sessions_7d",
    "thumbs_down_ratio_7d",
    "thumbs_up_ratio_7d",
    "downgrade_per_song_7d",
    "ads_per_song_7d",
    "playlist_additions_per_song_7d",
    "friends_added_per_song_7d",
    "errors_per_session_7d"
]

#Main function : the one that calls the others.

def build_features(path, df_target, start_date, end_date):

    df_daily = build_daily_panel(
        path, start_date, end_date
    )

    df_daily = compute_features(df_daily)

    df_target = df_target.merge(
        df_daily[["userId", "day"] + FEATURES],
        left_on=["userId", "cutoff_date"],
        right_on=["userId", "day"],
        how="left",
        validate="one_to_one"
    ).drop(columns=["day"])

    return df_target