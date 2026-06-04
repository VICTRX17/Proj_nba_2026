import time
import warnings
import numpy as np
import pandas as pd
from nba_api.stats.endpoints import (
    LeagueGameFinder,
    TeamGameLog,
    BoxScoreAdvancedV2,
)
from nba_api.stats.static import teams

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────
FINALS_SERIES = [
    # (season_str, team_a_abbr, team_b_abbr)
    # Add/remove seasons as needed
    ("2022-23", "MIA", "DEN"),
    ("2021-22", "GSW", "BOS"),
    ("2020-21", "PHX", "MIL"),
    ("2019-20", "LAL", "MIA"),
    ("2018-19", "GSW", "TOR"),
    ("2017-18", "GSW", "CLE"),
    ("2016-17", "GSW", "CLE"),
    ("2015-16", "GSW", "CLE"),
]

ROLLING_WINDOW = 10
DELAY_SEC     = 0.8          


# ── 1. UTILITY: map abbreviation → team_id
_all_teams = teams.get_teams()

def get_team_id(abbr: str) -> int:
    match = [t for t in _all_teams if t["abbreviation"] == abbr]
    if not match:
        raise ValueError(f"Team abbreviation not found: {abbr}")
    return match[0]["id"]


# FEATURE FUNCTIONS 
def rolling_avg(df: pd.DataFrame, col: str, window: int) -> float:
    """Mean of last `window` rows for a column."""
    series = df[col].dropna()
    return float(series.tail(window).mean()) if len(series) > 0 else 0.0


def compute_team_features(game_log_df: pd.DataFrame, window: int) -> dict:
    """
    From a sorted game log (oldest → newest), compute rolling aggregates.
    Add or remove columns here to control which features the model sees.
    """
    # ── Features you can freely edit ──────────────────────────────────
    feats = {
        "pts_avg":        rolling_avg(game_log_df, "PTS",  window),
        "pts_allowed_avg":rolling_avg(game_log_df, "OPP_PTS", window),  
        "fg_pct":         rolling_avg(game_log_df, "FG_PCT", window),
        "fg3_pct":        rolling_avg(game_log_df, "FG3_PCT", window),
        "ft_pct":         rolling_avg(game_log_df, "FT_PCT", window),
        "reb_avg":        rolling_avg(game_log_df, "REB", window),
        "ast_avg":        rolling_avg(game_log_df, "AST", window),
        "tov_avg":        rolling_avg(game_log_df, "TOV", window),
        "stl_avg":        rolling_avg(game_log_df, "STL", window),
        "blk_avg":        rolling_avg(game_log_df, "BLK", window),
        "plus_minus_avg": rolling_avg(game_log_df, "PLUS_MINUS", window),
        "win_pct":        (game_log_df["WL"] == "W").mean(),            
    }
    return feats


def get_game_log(team_id: int, season: str, season_type: str = "Playoffs") -> pd.DataFrame:
    """Fetch full game log for a team in a given season/phase."""
    time.sleep(DELAY_SEC)
    gl = TeamGameLog(
        team_id=team_id,
        season=season,
        season_type_all_star=season_type,
    )
    df = gl.get_data_frames()[0]

    # Sort chronologically (API returns newest first)
    df = df.sort_values("GAME_DATE").reset_index(drop=True)

    # Derive opponent points from the MATCHUP + PTS columns isn't available
    # directly, so we approximate via PLUS_MINUS:  opp_pts = pts - plus_minus
    df["OPP_PTS"] = df["PTS"] - df["PLUS_MINUS"]

    return df


# ── 3. MAIN EXTRACTION LOOP ───────────────────────────────────────────
def extract_all_finals() -> pd.DataFrame:
    records = []

    for season, abbr_a, abbr_b in FINALS_SERIES:
        print(f"\nProcessing {season}: {abbr_a} vs {abbr_b}")
        id_a = get_team_id(abbr_a)
        id_b = get_team_id(abbr_b)

        # Full playoff log for both teams (all rounds before the final)
        log_a = get_game_log(id_a, season, "Playoffs")
        log_b = get_game_log(id_b, season, "Playoffs")

        # Identify Finals games by checking shared GAME_ID prefixes
        # Finals game IDs follow pattern 004YYRGG where R=4
        finals_ids_a = log_a[log_a["GAME_ID"].str[3:5] == "22"]["GAME_ID"].tolist()
        finals_ids_b = log_b[log_b["GAME_ID"].str[3:5] == "22"]["GAME_ID"].tolist()

        # Shared game IDs = actual Finals matchups
        shared_ids = sorted(set(finals_ids_a) & set(finals_ids_b))

        if not shared_ids:
            # Fallback: just take last games when ID pattern differs
            print(f"  ⚠ Could not isolate Finals games via ID — using last games")
            shared_ids = sorted(set(log_a["GAME_ID"].tolist()[-7:]) &
                                set(log_b["GAME_ID"].tolist()[-7:]))

        for game_num, game_id in enumerate(shared_ids, start=1):
            # Rows BEFORE this game = history the model sees at prediction time
            history_a = log_a[log_a["GAME_ID"] < game_id]
            history_b = log_b[log_b["GAME_ID"] < game_id]

            feats_a = compute_team_features(history_a, ROLLING_WINDOW)
            feats_b = compute_team_features(history_b, ROLLING_WINDOW)

            # Actual result for this game
            row_a = log_a[log_a["GAME_ID"] == game_id].iloc[0]
            pts_a = int(row_a["PTS"])
            pts_b = int(pts_a - row_a["PLUS_MINUS"])   # opp points
            home_a = int("vs." in row_a["MATCHUP"])     # 1 if team A is home

            # Target variable (what the model will learn to predict)
            # point_diff > 0  →  team A wins  |  < 0  →  team B wins
            point_diff = pts_a - pts_b

            # Build flat feature row (team A vs team B)
            row = {
                "season":       season,
                "game_num":     game_num,
                "team_a":       abbr_a,
                "team_b":       abbr_b,
                "home_a":       home_a,
            }
            for k, v in feats_a.items():
                row[f"a_{k}"] = v
            for k, v in feats_b.items():
                row[f"b_{k}"] = v

            # Delta features (A − B): lets the model learn relative advantage
            for k in feats_a:
                row[f"delta_{k}"] = feats_a[k] - feats_b[k]

            row["point_diff"] = point_diff   # TARGET
            row["winner"]     = abbr_a if point_diff > 0 else abbr_b

            records.append(row)
            print(f"  Game {game_num}: {abbr_a} {pts_a} – {pts_b} {abbr_b}  "
                  f"(diff={point_diff:+d})")

            time.sleep(DELAY_SEC)

    df_out = pd.DataFrame(records)
    df_out.to_csv("features_finals.csv", index=False)
    print(f"\nSaved {len(df_out)} rows → features_finals.csv")
    return df_out


# RUN
if __name__ == "__main__":
    df = extract_all_finals()
    print(df.head())