import numpy as np

CLUB_REPUTATION_WEIGHT = {
    1: 1.10,  # Elite Global Giants
    2: 1.05,  # Top UCL Contenders
    3: 1.01,  # European Contenders
    4: 0.97,  # Mid-Table Top-Flight
    5: 0.93,  # Lower Top-Flight
    6: 0.88,  # Second Tier / Relegation
}

def _role_performance_index(ctx: dict) -> float:
    pos = ctx.get("position_category", "Midfielders")
    matches = max(1.0, float(ctx.get("matches", 1)))
    minutes = max(0.0, float(ctx.get("minutes_played", 0)))
    goals = max(0.0, float(ctx.get("goals", 0)))
    assists = max(0.0, float(ctx.get("assists", 0)))
    clean_sheets = max(0.0, float(ctx.get("clean_sheets", 0)))
    saves = max(0.0, float(ctx.get("saves", 0)))
    tackles = max(0.0, float(ctx.get("tackles", 0)))
    interceptions = max(0.0, float(ctx.get("interceptions", 0)))
    passing_acc = float(ctx.get("passing_accuracy", 82.0))
    recoveries = max(0.0, float(ctx.get("ball_recoveries", 0)))

    nineties = max(1.0, minutes / 90.0)
    min_share = min(1.0, minutes / (matches * 90.0))
    volume_bonus = min(1.12, 0.88 + (minutes / 3600.0) * 0.24)

    if pos == "Goalkeepers":
        # Priority: Clean Sheets -> Saves -> Minutes
        cs_score = min(1.0, (clean_sheets / matches) / 0.45)
        saves_score = min(1.0, (saves / nineties) / 4.2)
        raw_perf = cs_score * 0.50 + saves_score * 0.35 + min_share * 0.15

    elif pos == "Defenders":
        # Priority: Clean Sheets -> Tackles & Interceptions -> Minutes
        cs_score = min(1.0, (clean_sheets / matches) / 0.42)
        def_actions_p90 = (tackles + interceptions) / nineties
        def_score = min(1.0, def_actions_p90 / 4.5)
        raw_perf = cs_score * 0.42 + def_score * 0.43 + min_share * 0.15

    elif pos == "Midfielders":
        # Priority: Assists -> Goals -> Passing -> Ball Winning -> Minutes
        a90_score = min(1.0, (assists / nineties) / 0.40)
        g90_score = min(1.0, (goals / nineties) / 0.35)
        pass_score = np.clip((passing_acc - 72.0) / 22.0, 0.0, 1.0)
        ball_win_score = min(1.0, (recoveries / nineties) / 7.5)
        raw_perf = (
            a90_score * 0.30
            + g90_score * 0.22
            + pass_score * 0.20
            + ball_win_score * 0.18
            + min_share * 0.10
        )

    else:
        # Attackers: Goals -> Assists -> Minutes
        g90 = goals / nineties
        a90 = assists / nineties
        raw_perf = min(1.0, (g90 * 1.35 + a90 * 0.85) * 0.78 + min_share * 0.22)

    return float(np.clip(raw_perf * volume_bonus, 0.10, 1.05))


def calibrate_prediction(predicted_eur: float, player_context: dict) -> float:
    rf_base = max(0.0, float(predicted_eur))
    pos = player_context.get("position_category", "Midfielders")
    age = float(player_context.get("age", 24))
    pr = float(player_context.get("player_reputation", 6))
    club_level = int(round(float(player_context.get("club_competitive_level", 3))))

    club_mult = CLUB_REPUTATION_WEIGHT.get(club_level, 1.0)
    pr_norm = float(np.clip((pr - 1.0) / 9.0, 0.0, 1.0))
    perf_idx = float(np.clip(_role_performance_index(player_context), 0.0, 1.0))

    # Age factor: 18-25 gets peak value boost; 26-29 slight taper; 30+ stronger decay
    if age <= 25:
        age_factor = 1.0 if 18 <= age <= 25 else 0.96
    elif age <= 29:
        age_factor = max(0.76, 1.0 - (age - 25) * 0.06)
    else:
        age_factor = max(0.45, 0.76 - (age - 29) * 0.065)

    # Combined rating (0.0 to 1.0)
    combined_score = np.clip((0.45 * pr_norm + 0.55 * perf_idx) * age_factor * club_mult, 0.0, 1.0)

    if pos == "Goalkeepers":
        # Strictly €35M to €60M
        val = 35_000_000.0 + combined_score * 25_000_000.0
        return round(float(np.clip(val, 35_000_000.0, 60_000_000.0)), 2)

    elif pos == "Defenders":
        # Strictly €55M to €100M (avg ~€55M-€65M; young + elite stats reach €80M-€95M)
        val = 55_000_000.0 + (combined_score ** 1.15) * 45_000_000.0
        return round(float(np.clip(val, 55_000_000.0, 100_000_000.0)), 2)

    elif pos == "Midfielders":
        # Strictly €55M to €110M (lower ceiling than attackers)
        val = 55_000_000.0 + (combined_score ** 1.20) * 55_000_000.0
        return round(float(np.clip(val, 55_000_000.0, 110_000_000.0)), 2)

    else:
        # Attackers: €25M-€30M floor; 17-25 superstars €80M-€200M+; 33+ elite veterans €55M-€75M
        if age <= 25:
            youth_peak = 1.05 if 17 <= age <= 23 else 0.98
            target_anchor = (35_000_000.0 + ((0.55 * pr_norm + 0.45 * perf_idx) ** 1.35) * 165_000_000.0) * youth_peak
        elif age <= 29:
            prime_decay = 1.0 - (age - 25) * 0.06
            target_anchor = (32_000_000.0 + ((0.55 * pr_norm + 0.45 * perf_idx) ** 1.3) * 115_000_000.0) * prime_decay
        else:
            age_over_30 = age - 30.0
            veteran_cap = max(32_000_000.0, 82_000_000.0 - age_over_30 * 3_500_000.0)
            target_anchor = 27_500_000.0 + ((0.55 * pr_norm + 0.45 * perf_idx) ** 1.15) * (veteran_cap - 27_500_000.0)

        blended = (0.30 * rf_base + 0.70 * target_anchor) * club_mult
        min_floor = 25_000_000.0 + pr_norm * 5_000_000.0
        final_value = max(min_floor, blended)

        if age >= 33 and (0.55 * pr_norm + 0.45 * perf_idx) >= 0.75:
            final_value = float(np.clip(final_value, 55_000_000.0, 75_000_000.0))

        return round(float(final_value), 2)
