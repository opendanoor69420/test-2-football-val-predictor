import streamlit as st
from model_engine import predict_player_value

st.set_page_config(page_title="Football Market Value Estimator", layout="wide")
st.title("Football Player Market Value Estimator")
st.caption("Position-Aware Random Forest Regressor trained on 660 real Transfermarkt player profiles.")

with st.sidebar:
    st.header("Player Profile & Stats")
    name = st.text_input("Player Name", value="Custom Player")
    club = st.text_input("Club", value="Arsenal")

    position_category = st.selectbox(
        "Position Category",
        ["Attackers", "Midfielders", "Defenders", "Goalkeepers"],
    )

    subpositions = {
        "Attackers": ["ST", "CF", "LW", "RW"],
        "Midfielders": ["CM", "CAM", "CDM", "LM", "RM"],
        "Defenders": ["CB", "LB", "RB"],
        "Goalkeepers": ["GK"],
    }
    subposition = st.selectbox("Subposition", subpositions[position_category])

    age = st.slider("Age", 16, 40, 24)
    club_level = st.selectbox(
        "Club Competitive Tier (1 = Elite UCL, 6 = Lower Tier)",
        [1, 2, 3, 4, 5, 6],
        index=3,
    )
    pr = st.slider("Player Reputation Score (1–10)", 1, 10, 6)

    st.divider()
    matches = st.number_input("Career/Tracked Matches", min_value=1, max_value=800, value=60)
    minutes_played = st.number_input("Minutes Played", min_value=1, max_value=70000, value=4500)
    goals = st.number_input("Goals", min_value=0, max_value=600, value=18)
    assists = st.number_input("Assists", min_value=0, max_value=400, value=10)

player_input = {
    "name": name,
    "club": club,
    "position_category": position_category,
    "subposition": subposition,
    "age": age,
    "club_competitive_level": club_level,
    "player_reputation": pr,
    "matches": matches,
    "minutes_played": minutes_played,
    "goals": goals,
    "assists": assists,
}

try:
    res = predict_player_value(player_input)
except Exception as e:
    st.error(f"Error loading dataset or model: {e}")
    st.stop()

st.subheader(f"Valuation Estimate: {name} ({subposition} • {club})")
c1, c2, c3 = st.columns(3)
c1.metric("Final Calibrated Value", f"€{res['calibrated_eur']:,.0f}")
c2.metric("Position-Blended RF", f"€{res['blended_eur']:,.0f}")
c3.metric("Global RF Baseline", f"€{res['raw_eur']:,.0f}")

m = res["metrics"]
st.info(
    f"**Model Validation Metrics:** Trained on **{m['rows_used']}** real players | "
    f"Holdout MAE: **€{m['mae_eur']:,.0f}** | Log-Scale $R^2$: **{m['r2_log']:.3f}**"
)

col_left, col_right = st.columns([1, 1.3])
with col_left:
    st.subheader("Feature Importances")
    st.dataframe(res["importances"], use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Real Dataset Sample (660 Players)")
    df = res["df"]
    cols = [c for c in ["name", "club", "position_category", "age", "matches", "goals", "assists", "market_value_eur"] if c in df.columns]
    st.dataframe(df[cols].head(25), use_container_width=True, hide_index=True)
