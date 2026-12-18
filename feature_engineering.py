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
    "goals_per_90",
    "assists_per_90",
    "clean_sheet_rate",
    "minutes_per_match",
    "role_impact_score",
    "prime_youth_index",
    "position_code",
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    matches = pd.to_numeric(out["matches"], errors="coerce").fillna(0.0).clip(lower=1.0)
    minutes = pd.to_numeric(out["minutes_played"], errors="coerce").fillna(0.0)
    goals = pd.to_numeric(out["goals"], errors="coerce").fillna(0.0)
    assists = pd.to_numeric(out["assists"], errors="coerce").fillna(0.0)
    clean_sheets = pd.to_numeric(out.get("clean_sheets", 0.0), errors="coerce").fillna(0.0)
    age = pd.to_numeric(out["age"], errors="coerce").fillna(25.0)
    pr = pd.to_numeric(out["player_reputation"], errors="coerce").fillna(5.0)

    nineties = (minutes / 90.0).clip(lower=1.0)

    out["goals_per_90"] = goals / nineties
    out["assists_per_90"] = assists / nineties
    out["clean_sheet_rate"] = (clean_sheets / matches).clip(0.0, 1.0)
    out["minutes_per_match"] = (minutes / matches).clip(0.0, 120.0)
    out["position_code"] = out["position_category"].map(POSITION_MAP).fillna(2.0).astype(float)

    # Role-specific impact score:
    # Attackers: Goals > Assists > Minutes
    # Midfielders: Assists > Goals > Minutes
    # Defenders & GK: Clean Sheets > Minutes
    pos = out["position_category"]
    att_score = out["goals_per_90"] * 1.6 + out["assists_per_90"] * 1.0 + (out["minutes_per_match"] / 90.0) * 0.4
    mid_score = out["assists_per_90"] * 1.6 + out["goals_per_90"] * 1.1 + (out["minutes_per_match"] / 90.0) * 0.4
    def_gk_score = out["clean_sheet_rate"] * 2.2 + (out["minutes_per_match"] / 90.0) * 0.8 + (out["goals_per_90"] + out["assists_per_90"]) * 0.3

    out["role_impact_score"] = np.select(
        [pos == "Attackers", pos == "Midfielders", pos.isin(["Defenders", "Goalkeepers"])],
        [att_score, mid_score, def_gk_score],
        default=mid_score,
    )

    # Captures higher resale upside for 17-25 elite players vs older players
    age_factor = np.where(age <= 25, 1.35 - np.abs(age - 21.0) * 0.03, np.maximum(0.45, 1.15 - (age - 25.0) * 0.06))
    out["prime_youth_index"] = pr * age_factor * (1.0 + out["role_impact_score"])

    X = out[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
