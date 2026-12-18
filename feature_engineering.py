import numpy as np
import pandas as pd

POSITION_MAP = {
    "Goalkeepers": 0,
    "Defenders": 1,
    "Midfielders": 2,
    "Attackers": 3,
}

FEATURE_COLUMNS = [
    "age",
    "club_competitive_level",
    "player_reputation",
    "matches",
    "minutes_played",
    "goals",
    "assists",
    "clean_sheets",
    "saves",
    "tackles",
    "interceptions",
    "passing_accuracy",
    "ball_recoveries",
    "goals_per_90",
    "assists_per_90",
    "clean_sheet_rate",
    "saves_per_90",
    "defensive_actions_per_90",
    "ball_recoveries_per_90",
    "minutes_per_match",
    "role_impact_score",
    "prime_youth_index",
    "position_code",
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    matches = pd.to_numeric(out["matches"], errors="coerce").fillna(1.0).clip(lower=1.0)
    minutes = pd.to_numeric(out["minutes_played"], errors="coerce").fillna(0.0)
    goals = pd.to_numeric(out["goals"], errors="coerce").fillna(0.0)
    assists = pd.to_numeric(out["assists"], errors="coerce").fillna(0.0)
    clean_sheets = pd.to_numeric(out.get("clean_sheets", 0.0), errors="coerce").fillna(0.0)
    saves = pd.to_numeric(out.get("saves", 0.0), errors="coerce").fillna(0.0)
    tackles = pd.to_numeric(out.get("tackles", 0.0), errors="coerce").fillna(0.0)
    interceptions = pd.to_numeric(out.get("interceptions", 0.0), errors="coerce").fillna(0.0)
    passing_acc = pd.to_numeric(out.get("passing_accuracy", 82.0), errors="coerce").fillna(82.0)
    recoveries = pd.to_numeric(out.get("ball_recoveries", 0.0), errors="coerce").fillna(0.0)
    age = pd.to_numeric(out["age"], errors="coerce").fillna(25.0)
    pr = pd.to_numeric(out["player_reputation"], errors="coerce").fillna(5.0)

    nineties = (minutes / 90.0).clip(lower=1.0)

    out["goals_per_90"] = goals / nineties
    out["assists_per_90"] = assists / nineties
    out["clean_sheet_rate"] = (clean_sheets / matches).clip(0.0, 1.0)
    out["saves_per_90"] = saves / nineties
    out["defensive_actions_per_90"] = (tackles + interceptions) / nineties
    out["ball_recoveries_per_90"] = recoveries / nineties
    out["minutes_per_match"] = (minutes / matches).clip(0.0, 120.0)
    out["position_code"] = out["position_category"].map(POSITION_MAP).fillna(2.0).astype(float)

    pos = out["position_category"]

    # 1. Attackers: Goals > Assists > Minutes
    att_score = out["goals_per_90"] * 1.6 + out["assists_per_90"] * 1.0 + (out["minutes_per_match"] / 90.0) * 0.35

    # 2. Midfielders: Assists > Goals > Passing > Ball Winning > Minutes
    mid_score = (
        out["assists_per_90"] * 1.5
        + out["goals_per_90"] * 1.0
        + (passing_acc / 100.0) * 0.8
        + (out["ball_recoveries_per_90"] / 7.0) * 0.7
        + (out["minutes_per_match"] / 90.0) * 0.3
    )

    # 3. Defenders: Clean Sheets + Tackles + Interceptions + Minutes
    def_score = (
        out["clean_sheet_rate"] * 1.8
        + (out["defensive_actions_per_90"] / 4.5) * 1.4
        + (out["minutes_per_match"] / 90.0) * 0.35
    )

    # 4. Goalkeepers: Clean Sheets + Saves + Minutes
    gk_score = (
        out["clean_sheet_rate"] * 2.0
        + (out["saves_per_90"] / 4.0) * 1.5
        + (out["minutes_per_match"] / 90.0) * 0.35
    )

    out["role_impact_score"] = np.select(
        [pos == "Attackers", pos == "Midfielders", pos == "Defenders", pos == "Goalkeepers"],
        [att_score, mid_score, def_score, gk_score],
        default=mid_score,
    )

    age_factor = np.where(
        age <= 25,
        1.35 - np.abs(age - 21.0) * 0.03,
        np.maximum(0.45, 1.15 - (age - 25.0) * 0.06),
    )
    out["prime_youth_index"] = pr * age_factor * (1.0 + out["role_impact_score"])

    X = out[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
