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
        columns=["userId", "time", "length", "page", "sessionId", "song", "artist"]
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
        "error": "Error",
        "submit_upgrade": "Submit Upgrade",
        "submit_downgrade": "Submit Downgrade",
        "help": "Help",
        "logout": "Logout",
        "settings": "Settings",
        "save_settings": "Save Settings",
        "upgrade": "Upgrade",
        "home": "Home"
    }

    for col, page in events.items():
        df[col] = (df["page"] == page).astype("int8")

    df_counts = (
        df.groupby(["userId", "day"])[list(events.keys())]
        .sum()
        .reset_index()
    )

    df_listening = df[df["page"] == "NextSong"]
    
    df_diversity = (
        df_listening.groupby(["userId", "day"])
        .agg(
            n_unique_artists=("artist", "nunique"),
            n_unique_songs=("song", "nunique")
        ).reset_index()
    )

    #Last session characteristics

    df_sessions_stats = (
    df.groupby(["userId", "sessionId", "day"])
    .agg(
        session_start=("time", "min"),
        session_end=("time", "max"),
        session_n_songs=("next_song", "sum"),
        session_thumbs_down=("thumbs_down", "sum")
    )
    .reset_index()
    )

    df_sessions_stats["last_session_duration"] = (
    df_sessions_stats["session_end"]
        - df_sessions_stats["session_start"]
    ).dt.total_seconds() / 60

    df_sessions_stats["last_session_n_songs"] = (
        df_sessions_stats["session_n_songs"]
    )

    df_sessions_stats["last_session_thumbs_down_ratio"] = (
        df_sessions_stats["session_thumbs_down"]
        / df_sessions_stats["session_n_songs"].replace(0, 1)
    )

    session_features = [
    "last_session_duration",
    "last_session_n_songs",
    "last_session_thumbs_down_ratio"
]

    df_last_session = (
        df_sessions_stats
        .sort_values("session_end")
        .drop_duplicates(["userId", "day"], keep="last")
    )

    df_last_session = df_last_session[
        ["userId", "day"] + session_features
    ]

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

    df_daily = df_daily.merge(
        df_diversity, on=["userId", "day"], how="left"
    )

    df_daily = df_daily.fillna(0)

    df_daily = df_daily.sort_values(
        ["userId", "day"]
    ).reset_index(drop=True)

    df_daily = df_daily.merge(
    df_last_session,
    on=["userId", "day"],
    how="left"
    )

    return df_daily


#We used the rolling thing so many times, in order to create our
#features that used the 7 preceding days of the cutoff_date.
#But here, the cutoff_date will be single : it will only be the
#20th of november !

def rolling_sum(df_daily, column, window=7):

    return (
        df_daily.groupby("userId")[column]
        .rolling(window, min_periods=1).sum()
        .groupby(level=0).shift(1)
        .reset_index(level=0, drop=True)
    ) #min_periods=1 allows to calcule sums
      #even when the available historical data
      #is lower than what asked by the window
      #ex: window=14, but we only have 5 days.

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

    # Multi-horizon activity

    for k in [1, 14, 30]:

        observed_days = (
            df_daily.groupby("userId").cumcount().clip(upper=k)
        ).replace(0, np.nan)
        #cumcounts turns, for each user, each day into a number.
        #J1 -> 0,.., J14 -> 13. .clip(upper=k) caps the number
        #to k, which means that J15 -> 14, J16 -> 14,...
        #Each 0 replaced by NaNs.

        df_daily[f"avg_length_{k}d"] = (
            rolling_sum(df_daily, "length", window=k)
            / observed_days
        )

        df_daily[f"avg_sessions_{k}d"] = (
            rolling_sum(df_daily, "n_sessions", window=k)
            / observed_days
        )

    # Normalized linear trend
        
        g = df_daily.groupby("userId")["length"]
    
        df_daily["normalized_listening_trend_7d"] = (
            -3 * g.shift(7)
            -2 * g.shift(6)
            -1 * g.shift(5)
            +1 * g.shift(3)
            +2 * g.shift(2)
            +3 * g.shift(1)
        ) / (28 * (df_daily["avg_length_7d"] + 1e-8))

    # Logarithmic trends

    for col in ["length", "n_sessions", "next_song"]:

        recent = rolling_sum(df_daily, col, window=7)

        previous = recent.groupby(df_daily["userId"]).shift(7)

        df_daily[f"trend_{col}_7v7"] = (
            np.log1p(recent) - np.log1p(previous)
        )

        df_daily.loc[
            df_daily.groupby("userId").cumcount() < 14,
            f"trend_{col}_7v7"
        ] = np.nan


    # Recency features

    for col in [
        "next_song",
        "thumbs_down",
        "downgrade",
        "error",
        "advertising"
    ]:

        last_day = df_daily["day"].where(df_daily[col] > 0)

        last_day = last_day.groupby(df_daily["userId"]).ffill()

        last_day = last_day.groupby(df_daily["userId"]).shift(1)

        df_daily[f"days_since_last_{col}"] = (
            (df_daily["day"] - last_day)
            .dt.days
            .fillna(30)
            .clip(upper=30)
        )     

    #Volatility features

    for col in ["length", "n_sessions"]:

        rolling_std = (
            df_daily.groupby("userId")[col]
            .rolling(7)
            .std()
            .groupby(level=0)
            .shift(1)
            .reset_index(level=0, drop=True)
        )

        rolling_mean = rolling_sum(df_daily, col, window=7) / 7

        df_daily[f"{col}_volatility_7d"] = (
            rolling_std / (rolling_mean + 1e-8)
        )

    #Diversity features

    songs_7d = rolling_sum(df_daily, "next_song", window=7)

    df_daily["artist_diversity_7d"] = (
        rolling_sum(df_daily, "n_unique_artists", window=7)
        / songs_7d.replace(0, np.nan)
    )

    df_daily["song_diversity_7d"] = (
        rolling_sum(df_daily, "n_unique_songs", window=7)
        / songs_7d.replace(0, np.nan)
    )

    df_daily["n_upgrades_30d"] = rolling_sum(
    df_daily, "submit_upgrade", window=30
    )

    df_daily["n_downgrades_30d"] = rolling_sum(
        df_daily, "submit_downgrade", window=30
    )

    #Help page feature

    df_daily["help_per_session_7d"] = (
    rolling_sum(df_daily, "help", window=7)
    / rolling_sum(df_daily, "n_sessions", window=7).replace(0, 1)
    )

    #Last session characteristics

    for col in [
    "last_session_duration",
    "last_session_n_songs",
    "last_session_thumbs_down_ratio"
    ]:

        df_daily[col] = (
            df_daily.groupby("userId")[col].ffill()
        )

        df_daily[col] = (
            df_daily.groupby("userId")[col].shift(1)
        )

    sessions_7d = rolling_sum(
    df_daily, "n_sessions", window=7
    ).replace(0, 1)

    for col in [
        "logout",
        "settings",
        "save_settings",
        "upgrade",
        "home"
    ]:

        df_daily[f"{col}_per_session_7d"] = (
            rolling_sum(df_daily, col, window=7)
            / sessions_7d
        )

        df_daily["songs_per_session_7d"] = (
            rolling_sum(df_daily, "next_song", window=7)
            / sessions_7d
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

# Multi-horizon activity

FEATURES += [
    "avg_length_1d",
    "avg_length_14d",
    "avg_length_30d",
    "avg_sessions_1d",
    "avg_sessions_14d",
    "avg_sessions_30d"
]

# Behavioral trends

FEATURES += [
    "normalized_listening_trend_7d",
    "trend_length_7v7",
    "trend_n_sessions_7v7",
    "trend_next_song_7v7"
]

# Recency

FEATURES += [
    "days_since_last_next_song",
    "days_since_last_thumbs_down",
    "days_since_last_downgrade",
    "days_since_last_error",
    "days_since_last_advertising"
]

# Volatility

FEATURES += [
    "length_volatility_7d",
    "n_sessions_volatility_7d"
]

#Instability in the subscription of the user

FEATURES += [
    "n_upgrades_30d",
    "n_downgrades_30d"
]

#Diversity

FEATURES += [
    "artist_diversity_7d",
    "song_diversity_7d"
]

FEATURES.append("help_per_session_7d")

#Last session characteristics 

FEATURES += [
    "last_session_duration",
    "last_session_n_songs",
    "last_session_thumbs_down_ratio"
]

FEATURES += [
    "logout_per_session_7d",
    "settings_per_session_7d",
    "save_settings_per_session_7d",
    "upgrade_per_session_7d",
    "home_per_session_7d",
    "songs_per_session_7d"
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