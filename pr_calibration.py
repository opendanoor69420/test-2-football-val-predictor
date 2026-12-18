import numpy as np

CLUB_REPUTATION_WEIGHT = {
    1: 1.08,  # Elite Global Giants
    2: 1.04,  # Top UCL Contenders
    3: 1.00,  # European Contenders
    4: 0.96,  # Mid-Table Top-Flight
    5: 0.92,  # Lower Top-Flight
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

    if pos == "Goalkeepers":
        # Priority: Clean Sheets = Saves (equal weight) + Minutes
        cs_score = min(1.0, (clean_sheets / matches) / 0.45)
        saves_score = min(1.0, (saves / nineties) / 4.2)
        raw_perf = cs_score * 0.45 + saves_score * 0.45 + min_share * 0.10

    elif pos == "Defenders":
        # Priority: Clean Sheets -> Defensive Contributions (Tackles + Interceptions) + Minutes
        cs_score = min(1.0, (clean_sheets / matches) / 0.42)
        def_actions_p90 = (tackles + interceptions) / nineties
        def_score = min(1.0, def_actions_p90 / 4.6)
        raw_perf = cs_score * 0.48 + def_score * 0.42 + min_share * 0.10

    elif pos == "Midfielders":
        # Priority: Assists -> Passing Accuracy -> Ball Winning -> Goals/Minutes
        a90_score = min(1.0, (assists / nineties) / 0.38)
        pass_score = float(np.clip((passing_acc - 74.0) / 20.0, 0.0, 1.0))
        ball_win_score = min(1.0, (recoveries / nineties) / 7.5)
        g90_score = min(1.0, (goals / nineties) / 0.35)
        raw_perf = (
            a90_score * 0.36
            + pass_score * 0.26
            + ball_win_score * 0.20
            + g90_score * 0.10
            + min_share * 0.08
        )

    else:
        # Attackers: Goals -> Assists -> Minutes
        g90_score = min(1.0, (goals / nineties) / 0.65)
        a90_score = min(1.0, (assists / nineties) / 0.40)
        raw_perf = g90_score * 0.58 + a90_score * 0.32 + min_share * 0.10

    return float(np.clip(raw_perf, 0.05, 1.0))


def calibrate_prediction(predicted_eur: float, player_context: dict) -> float:
    rf_base = max(0.0, float(predicted_eur))
    pos = player_context.get("position_category", "Midfielders")
    age = float(player_context.get("age", 24))
    pr = float(player_context.get("player_reputation", 6))
    matches = max(1.0, float(player_context.get("matches", 1)))
    club_level = int(round(float(player_context.get("club_competitive_level", 3))))

    club_mult = CLUB_REPUTATION_WEIGHT.get(club_level, 1.0)
    pr_norm = float(np.clip((pr - 1.0) / 9.0, 0.0, 1.0))
    perf_idx = _role_performance_index(player_context)

    # Matches factor: rewards proven sample size; caps low-sample flukes
    match_factor = float(np.clip(0.75 + (min(matches, 50.0) / 50.0) * 0.25, 0.75, 1.0))

    # Age factor: 18-25 peak, gradual taper 26-29, stronger decay 30+
    if age <= 25:
        age_factor = 1.0 if 18 <= age <= 25 else 0.96
    elif age <= 29:
        age_factor = max(0.76, 1.0 - (age - 25) * 0.06)
    else:
        age_factor = max(0.45, 0.76 - (age - 29) * 0.065)

    # CRITICAL GATE: Poor stats (low perf_idx) prevent high PR/youth from inflating value.
    # Example: 18yo striker at Tier 1 club with PR 9 but only 5 goals -> perf_idx ~0.20 -> gated_quality ~0.22 -> ~€32M-€36M.
    base_blend = 0.52 * pr_norm + 0.48 * perf_idx
    stat_gate = perf_idx ** 0.75
    gated_quality = float(np.clip(base_blend * stat_gate * match_factor, 0.0, 1.0))

    if pos == "Goalkeepers":
        # €30M floor when stats are poor, up to €60M for elite Clean Sheets + Saves
        score = np.clip(gated_quality * age_factor * club_mult, 0.0, 1.0)
        val = 30_000_000.0 + score * 30_000_000.0
        return round(float(np.clip(val, 30_000_000.0, 60_000_000.0)), 2)

    elif pos == "Defenders":
        # €32M floor when stats are poor; €55M average; €80M-€100M for young + elite Clean Sheets & Defensive Actions
        score = np.clip(gated_quality * age_factor * club_mult, 0.0, 1.0)
        val = 32_000_000.0 + (score ** 0.95) * 68_000_000.0
        return round(float(np.clip(val, 32_000_000.0, 100_000_000.0)), 2)

    elif pos == "Midfielders":
        # €32M floor when stats are poor; €55M-€110M for strong Assists + Passing + Ball Winning
        score = np.clip(gated_quality * age_factor * club_mult, 0.0, 1.0)
        val = 32_000_000.0 + (score ** 1.05) * 78_000_000.0
        return round(float(np.clip(val, 32_000_000.0, 110_000_000.0)), 2)

    else:
        # Attackers: €28M-€35M when stats are weak (e.g. 5-6 goals); €80M-€200M+ for young superstars; €55M-€75M for 33+ elite veterans
        if age <= 25:
            youth_peak = 1.04 if 17 <= age <= 23 else 0.98
            target_anchor = (28_000_000.0 + (gated_quality ** 1.15) * 172_000_000.0) * youth_peak
        elif age <= 29:
            prime_decay = 1.0 - (age - 25) * 0.06
            target_anchor = (28_000_000.0 + (gated_quality ** 1.15) * 120_000_000.0) * prime_decay
        else:
            age_over_30 = age - 30.0
            veteran_cap = max(32_000_000.0, 82_000_000.0 - age_over_30 * 3_500_000.0)
            target_anchor = 27_500_000.0 + (gated_quality ** 1.05) * (veteran_cap - 27_500_000.0)

        # Keep RF weight small (15%) so weak-stat youngsters don't get pulled up artificially
        blended = (0.15 * rf_base + 0.85 * target_anchor) * club_mult
        min_floor = 27_000_000.0 + pr_norm * 3_000_000.0
        final_value = max(min_floor, blended)

        if age >= 33 and gated_quality >= 0.65:
            final_value = float(np.clip(final_value, 55_000_000.0, 75_000_000.0))

        return round(float(final_value), 2)
