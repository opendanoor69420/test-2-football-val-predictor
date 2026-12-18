import streamlit as st
from model_engine import predict_player_value

st.set_page_config(page_title="Football Market Value Estimator", layout="wide")
st.title("Football Player Market Value Estimator")
st.caption("Position-Aware Random Forest + Role-Specific Market Calibration (660 Transfermarkt Profiles)")

with st.sidebar:
    st.header("Quick Benchmark Presets")
    preset = st.radio(
        "Load Example Profile",
        [
            "Custom Input",
            "17yo Prodigy Attacker (~€200M)",
            "34yo Elite Veteran Attacker (~€65M)",
            "Elite Young Defender (~€85M)",
            "Top Goalkeeper (~€50M)",
            "Top Midfielder (~€95M)",
        ],
        index=0,
    )

    if preset == "17yo Prodigy Attacker (~€200M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Lamine Yamal", "FC Barcelona", "Attackers", "RW", 17, 1, 10, 50, 4100)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (18, 22, 0, 0, 15, 10, 84, 90)
    elif preset == "34yo Elite Veteran Attacker (~€65M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Raphinha (34yo Scenario)", "FC Barcelona", "Attackers", "LW", 34, 1, 9, 52, 4300)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (26, 18, 0, 0, 20, 12, 83, 110)
    elif preset == "Elite Young Defender (~€85M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("William Saliba", "Arsenal", "Defenders", "CB", 23, 1, 9, 48, 4320)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (2, 1, 21, 0, 110, 85, 92, 240)
    elif preset == "Top Goalkeeper (~€50M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Diogo Costa", "FC Porto", "Goalkeepers", "GK", 24, 2, 8, 46, 4140)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (0, 0, 20, 145, 0, 0, 80, 40)
    elif preset == "Top Midfielder (~€95M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Pedri", "FC Barcelona", "Midfielders", "CM", 22, 1, 9, 48, 3950)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (8, 16, 0, 0, 75, 55, 91, 310)
    else:
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Custom Player", "Arsenal", "Defenders", "CB", 23, 2, 7, 40, 3500)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (2, 1, 14, 115, 85, 65, 86, 220)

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

    goals = assists = clean_sheets = saves = tackles = interceptions = ball_recoveries = 0
    passing_accuracy = 85

    if position_category == "Attackers":
        goals = st.number_input("Goals (Primary)", min_value=0, max_value=600, value=d_g)
        assists = st.number_input("Assists (Secondary)", min_value=0, max_value=400, value=d_a)
    elif position_category == "Midfielders":
        assists = st.number_input("Assists (Primary)", min_value=0, max_value=400, value=d_a)
        goals = st.number_input("Goals (Secondary)", min_value=0, max_value=600, value=d_g)
        passing_accuracy = st.slider("Passing Accuracy (%)", 50, 99, d_pass)
        ball_recoveries = st.number_input("Ball Winning / Recoveries", min_value=0, max_value=1500, value=d_rec)
    elif position_category == "Defenders":
        clean_sheets = st.number_input("Clean Sheets", min_value=0, max_value=400, value=d_cs)
        tackles = st.number_input("Tackles Won", min_value=0, max_value=1000, value=d_tkl)
        interceptions = st.number_input("Interceptions", min_value=0, max_value=1000, value=d_int)
    else:  # Goalkeepers
        clean_sheets = st.number_input("Clean Sheets", min_value=0, max_value=400, value=d_cs)
        saves = st.number_input("Saves Made", min_value=0, max_value=2000, value=d_saves)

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
    "saves": saves,
    "tackles": tackles,
    "interceptions": interceptions,
    "passing_accuracy": passing_accuracy,
    "ball_recoveries": ball_recoveries,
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

if position_category == "Attackers":
    st.caption("Active Rule: **Goals → Assists → Minutes** | Range: **€25M floor up to €200M+** (18–25 peak; 33+ capped €55M–€75M)")
elif position_category == "Midfielders":
    st.caption("Active Rule: **Assists → Goals → Passing % → Ball Winning → Minutes** | Range: **€55M – €110M**")
elif position_category == "Defenders":
    st.caption("Active Rule: **Clean Sheets → Tackles & Interceptions → Minutes** | Range: **€55M – €100M**")
else:
    st.caption("Active Rule: **Clean Sheets → Saves → Minutes** | Range: **€35M – €60M**")

col_left, col_right = st.columns([1, 1.3])
with col_left:
    st.subheader("Model Feature Importances")
    st.dataframe(res["importances"], use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Real Dataset Sample (660 Players)")
    df = res["df"]
    cols = [c for c in ["name", "club", "position_category", "age", "matches", "goals", "assists", "market_value_eur"] if c in df.columns]
    st.dataframe(df[cols].head(25), use_container_width=True, hide_index=True)
