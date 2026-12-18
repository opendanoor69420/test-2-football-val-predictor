import os
import pandas as pd

NUMERIC_DEFAULTS = {
    "age": 25.0,
    "club_competitive_level": 4.0,
    "player_reputation": 5.0,
    "matches": 0.0,
    "minutes_played": 0.0,
    "goals": 0.0,
    "assists": 0.0,
    "clean_sheets": 0.0,
    "saves": 0.0,
    "tackles": 0.0,
    "interceptions": 0.0,
    "passing_accuracy": 82.0,
    "ball_recoveries": 0.0,
}

def load_data(file_path: str = "players.csv") -> pd.DataFrame:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find '{file_path}'. Make sure players.csv is in the root folder.")

    df = pd.read_csv(file_path)
    if "market_value_eur" not in df.columns:
        raise ValueError("players.csv must contain a 'market_value_eur' column.")

    df["name"] = df.get("name", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    df["club"] = df.get("club", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    df["position_category"] = df.get("position_category", pd.Series("Midfielders", index=df.index)).fillna("Midfielders").astype(str)
    df["subposition"] = df.get("subposition", pd.Series("CM", index=df.index)).fillna("CM").astype(str)

    matches = pd.to_numeric(df.get("matches", 1.0), errors="coerce").fillna(1.0).clip(lower=1.0)
    pos = df["position_category"]

    for col, default in NUMERIC_DEFAULTS.items():
        if col not in df.columns:
            if col == "clean_sheets":
                df[col] = (matches * 0.30).where(pos.isin(["Defenders", "Goalkeepers"]), 0.0)
            elif col == "saves":
                df[col] = (matches * 3.1).where(pos == "Goalkeepers", 0.0)
            elif col == "tackles":
                df[col] = (matches * 2.1).where(pos == "Defenders", (matches * 1.4).where(pos == "Midfielders", 0.3))
            elif col == "interceptions":
                df[col] = (matches * 1.6).where(pos == "Defenders", (matches * 1.1).where(pos == "Midfielders", 0.2))
            elif col == "ball_recoveries":
                df[col] = (matches * 5.2).where(pos == "Midfielders", (matches * 4.5).where(pos == "Defenders", 1.5))
            elif col == "passing_accuracy":
                df[col] = 85.0
            else:
                df[col] = float(default)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(float(default))

    df["market_value_eur"] = pd.to_numeric(df["market_value_eur"], errors="coerce")
    df = df.dropna(subset=["market_value_eur"])
    df = df[df["market_value_eur"] > 0].copy()

    return df.reset_index(drop=True)
