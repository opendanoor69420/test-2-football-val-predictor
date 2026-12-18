import streamlit as st
from model_engine import predict_player_value

st.set_page_config(page_title="Football Market Value Estimator", layout="wide")
st.title("Football Player Market Value Estimator")
st.caption("Position-Aware Random Forest + Age/Reputation Market Calibration (660 Transfermarkt Profiles)")

# Quick preset selector in sidebar so you can verify the exact benchmarks immediately
with st.sidebar:
    st.header("Quick Benchmark Presets")
    preset = st.radio(
        "Load Example Profile",
        ["Custom Input", "17yo Prodigy (Yamal Profile ~€200M)", "34yo Elite Veteran (Raphinha Profile ~€65M)", "Elite Center-Back (Clean Sheets)"],
        index=0,
    )

    if preset == "17yo Prodigy (Yamal Profile ~€200M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min, d_g, d_a, d_cs = (
            "Lamine Yamal", "FC Barcelona", "Attackers", "RW", 17, 1, 10, 50, 4100, 18, 22, 0
        )
    elif preset == "34yo Elite Veteran (Raphinha Profile ~€65M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min, d_g, d_a, d_cs = (
            "Raphinha (34yo Scenario)", "FC Barcelona", "Attackers", "LW", 34, 1, 9, 52, 4300, 26, 18, 0
        )
    elif preset == "Elite Center-Back (Clean Sheets)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min, d_g, d_a, d_cs = (
            "William Saliba", "Arsenal", "Defenders", "CB", 23, 1, 9, 48, 4320, 2, 1, 22
        )
    else:
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min, d_g, d_a, d_cs = (
            "Custom Player", "Arsenal", "Attackers", "ST", 22, 2, 8, 42, 3400, 20, 9, 0
        )

    st.divider()
    st.header("Player Profile & Stats")
    name = st.text_input("Player Name", value=d_name)
    club = st.text_input("Club", value=d_club)

    pos_options = ["Attackers", "Midfielders", "Defenders", "Goalkeepers"]
    position_category = st.selectbox("Position Category", pos_options, index=pos_options.index(d_pos))

    subpositions = {
        "Attackers": ["ST", "CF", "LW", "RW"],
        "Midfielders": ["CM", "CAM", "CDM", "LM", "RM"],
        "Defenders": ["CB", "LB", "RB"],
        "Goalkeepers": ["GK"],
    }
    sub_list = subpositions[position_category]
    subposition = st.selectbox("Subposition", sub_list, index=sub_list.index(d_sub) if d_sub in sub_list else 0)

    age = st.slider("Age", 16, 40, d_age)
    club_level = st.selectbox(
        "Club Reputation / Tier (1 = Global Giant, 6 = Lower Tier)",
        [1, 2, 3, 4, 5, 6],
        index=d_club_lvl - 1,
    )
    pr = st.slider("Player Reputation (1–10)", 1, 10, d_pr)

    st.divider()
    matches = st.number_input("Matches Played", min_value=1, max_value=800, value=d_m)
    minutes_played = st.number_input("Minutes Played", min_value=1, max_value=70000, value=d_min)
    goals = st.number_input("Goals", min_value=0, max_value=600, value=d_g)
    assists = st.number_input("Assists", min_value=0, max_value=400, value=d_a)
    clean_sheets = st.number_input("Clean Sheets (Key for DEF & GK)", min_value=0, max_value=400, value=d_cs)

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
    "clean_sheets": clean_sheets,
}

try:
    res = predict_player_value(player_input)
except Exception as e:
    st.error(f"Error loading dataset or model: {e}")
    st.stop()

st.subheader(f"Valuation Estimate: {name} ({subposition} • {club})")
c1, c2, c3 = st.columns(3)
c1.metric("Final Market Value", f"€{res['calibrated_eur']:,.0f}")
c2.metric("Position-Blended RF", f"€{res['blended_eur']:,.0f}")
c3.metric("Global RF Baseline", f"€{res['raw_eur']:,.0f}")

# Show active weighting rule for transparency
if position_category == "Attackers":
    st.caption("Active Stat Weighting: **Goals → Assists → Minutes Played** + Age Peak & Club/Player Reputation")
elif position_category == "Midfielders":
    st.caption("Active Stat Weighting: **Assists → Goals → Minutes Played** + Age Peak & Club/Player Reputation")
else:
    st.caption("Active Stat Weighting: **Clean Sheets → Minutes Played** + Age Peak & Club/Player Reputation")

col_left, col_right = st.columns([1, 1.3])
with col_left:
    st.subheader("Model Feature Importances")
    st.dataframe(res["importances"], use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Real Dataset Sample (660 Players)")
    df = res["df"]
    cols = [c for c in ["name", "club", "position_category", "age", "matches", "goals", "assists", "market_value_eur"] if c in df.columns]
    st.dataframe(df[cols].head(25), use_container_width=True, hide_index=True)
