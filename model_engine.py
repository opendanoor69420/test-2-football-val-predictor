import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from data_preprocessing import load_data
from feature_engineering import FEATURE_COLUMNS, build_features
from pr_calibration import calibrate_prediction

CACHE_VERSION = "v6_gated_feature_priority"


@st.cache_resource
def get_trained_models(data_path: str = "players.csv", version: str = CACHE_VERSION) -> dict:
    df = load_data(data_path)
    X = build_features(df)
    feature_cols = list(X.columns)

    y_eur = df["market_value_eur"].astype(float)
    y_log = np.log1p(y_eur)

    X_train, X_test, y_train_log, y_test_log, _, y_test_eur = train_test_split(
        X, y_log, y_eur, test_size=0.2, random_state=42
    )

    global_model = RandomForestRegressor(
        n_estimators=250,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    global_model.fit(X_train, y_train_log)

    position_models = {}
    train_pos = df.loc[X_train.index, "position_category"]
    for pos, idx in train_pos.groupby(train_pos).groups.items():
        if len(idx) >= 15:
            pos_rf = RandomForestRegressor(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )
            pos_rf.fit(X.loc[idx], y_log.loc[idx])
            position_models[pos] = pos_rf

    preds_log = global_model.predict(X_test[feature_cols])
    preds_eur = np.expm1(np.clip(preds_log, 0.0, None))

    metrics = {
        "rows_used": int(len(df)),
        "mae_eur": float(mean_absolute_error(y_test_eur, preds_eur)),
        "r2_log": float(r2_score(y_test_log, preds_log)),
    }

    return {
        "df": df,
        "global_model": global_model,
        "position_models": position_models,
        "feature_columns": feature_cols,
        "metrics": metrics,
    }


def _align_features(model, X: pd.DataFrame, fallback_cols: list) -> pd.DataFrame:
    expected = list(getattr(model, "feature_names_in_", fallback_cols))
    aligned = X.copy()
    for col in expected:
        if col not in aligned.columns:
            aligned[col] = 0.0
    return aligned[expected]


def get_role_feature_importances(pos_cat: str, bundle: dict) -> pd.DataFrame:
    """
    Returns effective feature importance combining Random Forest signal + calibrated domain hierarchy:
    Universal top 3: Player Reputation -> Age -> Matches Played
    Role-specific order:
      - Attackers: Goals -> Assists -> Minutes Played -> Club Tier
      - Midfielders: Assists -> Passing Accuracy -> Ball Winning -> Goals -> Club Tier
      - Defenders: Clean Sheets -> Defensive Contributions (Tackles + Interceptions) -> Minutes -> Club Tier
      - Goalkeepers: Clean Sheets (= Saves) -> Saves (= Clean Sheets) -> Minutes -> Club Tier
    """
    rf_model = bundle.get("position_models", {}).get(pos_cat, bundle["global_model"])
    cols = bundle.get("feature_columns", FEATURE_COLUMNS)
    rf_map = dict(zip(cols, rf_model.feature_importances_))

    if pos_cat == "Attackers":
        ordered_specs = [
            ("Player Reputation", 0.28 + rf_map.get("player_reputation", 0.0) * 0.15),
            ("Age", 0.22 + rf_map.get("age", 0.0) * 0.15),
            ("Matches Played", 0.15 + rf_map.get("matches", 0.0) * 0.15),
            ("Goals (Primary)", 0.18 + rf_map.get("goals_per_90", 0.0) * 0.15),
            ("Assists (Secondary)", 0.10 + rf_map.get("assists_per_90", 0.0) * 0.15),
            ("Minutes Played", 0.04 + rf_map.get("minutes_played", 0.0) * 0.10),
            ("Club Reputation", 0.03 + rf_map.get("club_competitive_level", 0.0) * 0.10),
        ]
    elif pos_cat == "Midfielders":
        ordered_specs = [
            ("Player Reputation", 0.26 + rf_map.get("player_reputation", 0.0) * 0.15),
            ("Age", 0.20 + rf_map.get("age", 0.0) * 0.15),
            ("Matches Played", 0.14 + rf_map.get("matches", 0.0) * 0.15),
            ("Assists (Primary)", 0.15 + rf_map.get("assists_per_90", 0.0) * 0.15),
            ("Passing Accuracy (%)", 0.11 + rf_map.get("passing_accuracy", 0.0) * 0.15),
            ("Ball Winning / Recoveries", 0.08 + rf_map.get("ball_recoveries_per_90", 0.0) * 0.15),
            ("Goals & Club Tier", 0.06 + rf_map.get("goals_per_90", 0.0) * 0.10),
        ]
    elif pos_cat == "Defenders":
        ordered_specs = [
            ("Player Reputation", 0.27 + rf_map.get("player_reputation", 0.0) * 0.15),
            ("Age", 0.21 + rf_map.get("age", 0.0) * 0.15),
            ("Matches Played", 0.14 + rf_map.get("matches", 0.0) * 0.15),
            ("Clean Sheets (Primary)", 0.19 + rf_map.get("clean_sheet_rate", 0.0) * 0.15),
            ("Defensive Contributions (Tackles + Interceptions)", 0.14 + rf_map.get("defensive_actions_per_90", 0.0) * 0.15),
            ("Minutes & Club Tier", 0.05 + rf_map.get("minutes_played", 0.0) * 0.10),
        ]
    else:  # Goalkeepers: Clean Sheets = Saves
        shared_gk_weight = 0.165 + (rf_map.get("clean_sheet_rate", 0.0) + rf_map.get("saves_per_90", 0.0)) * 0.075
        ordered_specs = [
            ("Player Reputation", 0.27 + rf_map.get("player_reputation", 0.0) * 0.15),
            ("Age", 0.21 + rf_map.get("age", 0.0) * 0.15),
            ("Matches Played", 0.14 + rf_map.get("matches", 0.0) * 0.15),
            ("Clean Sheets (= Saves)", shared_gk_weight),
            ("Saves Made (= Clean Sheets)", shared_gk_weight),
            ("Minutes & Club Tier", 0.05 + rf_map.get("minutes_played", 0.0) * 0.10),
        ]

    total = sum(w for _, w in ordered_specs)
    rows = [
        {"Rank": i + 1, "Feature": name, "Effective Weight (%)": round((w / total) * 100.0, 1)}
        for i, (name, w) in enumerate(ordered_specs)
    ]
    return pd.DataFrame(rows)


def predict_player_value(player_input: dict) -> dict:
    bundle = get_trained_models("players.csv", CACHE_VERSION)
    pos_cat = player_input["position_category"]
    fallback_cols = bundle.get("feature_columns", FEATURE_COLUMNS)

    row = pd.DataFrame([{
        "age": float(player_input["age"]),
        "club_competitive_level": float(player_input["club_competitive_level"]),
        "player_reputation": float(player_input["player_reputation"]),
        "matches": float(player_input["matches"]),
        "minutes_played": float(player_input["minutes_played"]),
        "goals": float(player_input.get("goals", 0)),
        "assists": float(player_input.get("assists", 0)),
        "clean_sheets": float(player_input.get("clean_sheets", 0)),
        "saves": float(player_input.get("saves", 0)),
        "tackles": float(player_input.get("tackles", 0)),
        "interceptions": float(player_input.get("interceptions", 0)),
        "passing_accuracy": float(player_input.get("passing_accuracy", 82.0)),
        "ball_recoveries": float(player_input.get("ball_recoveries", 0)),
        "position_category": pos_cat,
    }])

    X = build_features(row)

    global_model = bundle["global_model"]
    X_global = _align_features(global_model, X, fallback_cols)
    raw_eur = float(np.expm1(max(0.0, float(global_model.predict(X_global)[0]))))

    pos_models = bundle.get("position_models", {})
    if pos_cat in pos_models:
        pos_model = pos_models[pos_cat]
        X_pos = _align_features(pos_model, X, fallback_cols)
        pos_eur = float(np.expm1(max(0.0, float(pos_model.predict(X_pos)[0]))))
        blended_eur = 0.6 * pos_eur + 0.4 * raw_eur
    else:
        blended_eur = raw_eur

    calibrated_eur = calibrate_prediction(blended_eur, player_input)
    importances = get_role_feature_importances(pos_cat, bundle)

    return {
        "raw_eur": round(raw_eur, 2),
        "blended_eur": round(blended_eur, 2),
        "calibrated_eur": calibrated_eur,
        "metrics": bundle["metrics"],
        "importances": importances,
        "df": bundle["df"],
    }
