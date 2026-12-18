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
    "goals_per_match",
    "assists_per_match",
    "goal_contributions",
    "minutes_per_match",
    "position_code",
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    matches = pd.to_numeric(out["matches"], errors="coerce").fillna(0.0).clip(lower=1.0)
    minutes = pd.to_numeric(out["minutes_played"], errors="coerce").fillna(0.0)
    goals = pd.to_numeric(out["goals"], errors="coerce").fillna(0.0)
    assists = pd.to_numeric(out["assists"], errors="coerce").fillna(0.0)

    out["goals_per_match"] = goals / matches
    out["assists_per_match"] = assists / matches
    out["goal_contributions"] = goals + assists
    out["minutes_per_match"] = minutes / matches
    out["position_code"] = out["position_category"].map(POSITION_MAP).fillna(2.0).astype(float)

    X = out[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
