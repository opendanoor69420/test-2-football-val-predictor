import streamlit as st
from model_engine import predict_player_value

st.set_page_config(page_title="Football Market Value Estimator", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background-color: #05070a;
            background-image:
                radial-gradient(circle at 12% 10%, rgba(0, 229, 255, 0.14), transparent 36%),
                radial-gradient(circle at 88% 18%, rgba(255, 42, 85, 0.13), transparent 38%),
                linear-gradient(rgba(0, 229, 255, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 42, 85, 0.03) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
            color: #eef6ff;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090d14 0%, #05070a 100%);
            border-right: 1px solid rgba(0, 229, 255, 0.25);
        }
        .dataset-banner {
            background: rgba(10, 15, 24, 0.88);
            border: 1px solid rgba(0, 229, 255, 0.35);
            border-left: 4px solid #ff2a55;
            border-radius: 10px;
            padding: 14px 18px;
            margin: 10px 0 18px 0;
        }
        .dataset-banner strong {
            color: #00e5ff;
        }
        .acc-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            background: rgba(0, 229, 255, 0.14);
            border: 1px solid #00e5ff;
            color: #7ef3ff;
            margin-left: 8px;
        }
        div[data-testid="stMetric"] {
            background: rgba(11, 16, 26, 0.86);
            border: 1px solid rgba(0, 229, 255, 0.28);
            border-top: 2px solid #ff2a55;
            border-radius: 10px;
            padding: 12px 14px;
        }
        div[data-testid="stMetricValue"] {
            color: #00e5ff;
        }
        h1, h2, h3 {
            color: #f4f9ff;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Football Player Market Value Estimator")

with st.sidebar:
    st.header("Quick Benchmark Presets")
    preset = st.radio(
        "Load Example Profile",
        [
            "Custom Input",
            "17yo Prodigy Attacker (~€200M)",
            "18yo Tier-1 Striker / Low Stats (~€33M)",
            "34yo Elite Veteran Attacker (~€65M)",
            "Elite Young Defender (~€85M)",
            "Top Goalkeeper (~€50M)",
            "Top Midfielder (~€95M)",
        ],
        index=0,
    )

    if preset == "17yo Prodigy Attacker (~€200M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Lamine Yamal", "FC Barcelona", "Attackers", "RW", 17, 1, 10, 50, 4100)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (22, 20, 0, 0, 15, 10, 84, 90)
    elif preset == "18yo Tier-1 Striker / Low Stats (~€33M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Young Prospect Striker", "Real Madrid", "Attackers", "ST", 18, 1, 9, 32, 2100)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (5, 2, 0, 0, 8, 4, 78, 45)
    elif preset == "34yo Elite Veteran Attacker (~€65M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Raphinha (34yo Scenario)", "FC Barcelona", "Attackers", "LW", 34, 1, 9, 52, 4300)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (26, 18, 0, 0, 20, 12, 83, 110)
    elif preset == "Elite Young Defender (~€85M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("William Saliba", "Arsenal", "Defenders", "CB", 23, 1, 9, 48, 4320)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (2, 1, 21, 0, 115, 90, 92, 240)
    elif preset == "Top Goalkeeper (~€50M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Diogo Costa", "FC Porto", "Goalkeepers", "GK", 24, 2, 8, 46, 4140)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (0, 0, 20, 155, 0, 0, 80, 40)
    elif preset == "Top Midfielder (~€95M)":
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Pedri", "FC Barcelona", "Midfielders", "CM", 22, 1, 9, 48, 3950)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (8, 17, 0, 0, 75, 55, 92, 320)
    else:
        d_name, d_club, d_pos, d_sub, d_age, d_club_lvl, d_pr, d_m, d_min = ("Custom Player", "Arsenal", "Attackers", "ST", 22, 2, 7, 38, 3100)
        d_g, d_a, d_cs, d_saves, d_tkl, d_int, d_pass, d_rec = (14, 7, 14, 115, 85, 65, 86, 220)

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
        assists = st.number_input("Assists (1st Stat)", min_value=0, max_value=400, value=d_a)
        passing_accuracy = st.slider("Passing Accuracy % (2nd Stat)", 50, 99, d_pass)
        ball_recoveries = st.number_input("Ball Winning / Recoveries (3rd Stat)", min_value=0, max_value=1500, value=d_rec)
        goals = st.number_input("Goals (Bonus)", min_value=0, max_value=600, value=d_g)
    elif position_category == "Defenders":
        clean_sheets = st.number_input("Clean Sheets (1st Stat)", min_value=0, max_value=400, value=d_cs)
        tackles = st.number_input("Tackles Won (Defensive Contribution)", min_value=0, max_value=1000, value=d_tkl)
        interceptions = st.number_input("Interceptions (Defensive Contribution)", min_value=0, max_value=1000, value=d_int)
    else:
        clean_sheets = st.number_input("Clean Sheets (= Saves)", min_value=0, max_value=400, value=d_cs)
        saves = st.number_input("Saves Made (= Clean Sheets)", min_value=0, max_value=2000, value=d_saves)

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

metrics = res.get("metrics", {})
train_r2_pct = metrics.get("train_r2_pct", 0.0)
accuracy_badge = (
    f'<span class="acc-pill">Training R² Accuracy: {train_r2_pct:.1f}%</span>'
    if metrics.get("show_train_accuracy")
    else ""
)

st.markdown(
    f"""
    <div class="dataset-banner">
        <strong>Dataset Source:</strong> Kaggle <code>davidcariboo/player-scores</code> —
        <strong>{metrics.get("rows_used", 660)}</strong> players sampled
        (<strong>200</strong> Attackers, <strong>200</strong> Midfielders,
        <strong>200</strong> Defenders, <strong>60</strong> Goalkeepers)
        {accuracy_badge}
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader(f"Valuation Estimate: {name} ({subposition} • {club})")
c1, c2, c3 = st.columns(3)
c1.metric("Final Market Value", f"€{res['calibrated_eur']:,.0f}")
c2.metric("Position-Blended RF", f"€{res['blended_eur']:,.0f}")
c3.metric("Global RF Baseline", f"€{res['raw_eur']:,.0f}")

if position_category == "Attackers":
    st.caption("Priority Order: **Player Reputation → Age → Matches Played → Goals → Assists**")
elif position_category == "Midfielders":
    st.caption("Priority Order: **Player Reputation → Age → Matches Played → Assists → Passing % → Ball Winning**")
elif position_category == "Defenders":
    st.caption("Priority Order: **Player Reputation → Age → Matches Played → Clean Sheets → Defensive Contributions**")
else:
    st.caption("Priority Order: **Player Reputation → Age → Matches Played → Clean Sheets = Saves**")

st.subheader(f"Feature Importance ({position_category})")
st.dataframe(res["importances"], use_container_width=True, hide_index=True)
