import numpy as np

CLUB_REPUTATION_WEIGHT = {
    1: 1.18,  # Elite Global Giants (Real Madrid, Barcelona, Man City, etc.)
    2: 1.10,  # Top UCL Contenders
    3: 1.03,  # European Qualification Clubs
    4: 0.96,  # Mid-Table Top-Flight
    5: 0.90,  # Lower Top-Flight
    6: 0.85,  # Relegation / Second Tier
}

def _role_performance_index(ctx: dict) -> float:
    pos = ctx.get("position_category", "Midfielders")
    matches = max(1.0, float(ctx.get("matches", 1)))
    minutes = max(0.0, float(ctx.get("minutes_played", 0)))
    goals = max(0.0, float(ctx.get("goals", 0)))
    assists = max(0.0, float(ctx.get("assists", 0)))
    clean_sheets = max(0.0, float(ctx.get("clean_sheets", 0)))

    nineties = max(1.0, minutes / 90.0)
    g90 = goals / nineties
    a90 = assists / nineties
    cs_rate = min(1.0, clean_sheets / matches)
    min_share = min(1.0, minutes / (matches * 90.0))
    volume_bonus = min(1.15, 0.85 + (minutes / 3500.0) * 0.30)

    if pos == "Attackers":
        # Priority: Goals -> Assists -> Minutes
        raw_perf = (g90 * 1.45 + a90 * 0.85) * 0.75 + min_share * 0.25
    elif pos == "Midfielders":
        # Priority: Assists -> Goals -> Minutes
        raw_perf = (a90 * 1.45 + g90 * 0.90) * 0.75 + min_share * 0.25
    else:
        # Defenders & Goalkeepers: Clean Sheets -> Minutes
        raw_perf = (cs_rate * 1.90) * 0.75 + min_share * 0.25

    return float(np.clip(raw_perf * volume_bonus, 0.15, 1.35))


def calibrate_prediction(predicted_eur: float, player_context: dict) -> float:
    rf_base = max(0.0, float(predicted_eur))
    age = float(player_context.get("age", 24))
    pr = float(player_context.get("player_reputation", 6))  # 1 to 10
    club_level = int(round(float(player_context.get("club_competitive_level", 3))))

    club_mult = CLUB_REPUTATION_WEIGHT.get(club_level, 1.0)
    perf_idx = _role_performance_index(player_context)

    # Reputation + position stats combined quality score (0.0 to 1.0+)
    pr_norm = np.clip((pr - 1.0) / 9.0, 0.0, 1.0)
    quality_score = np.clip(0.55 * pr_norm + 0.45 * min(1.0, perf_idx), 0.0, 1.0)

    # Age curve anchored to user benchmarks:
    # - 17 to 25: €80M baseline for strong prospects up to €200M+ for generational stars (e.g., Yamal at 17, PR 10)
    # - 26 to 29: Prime years (€45M to €135M)
    # - 30+: Depreciates strongly with age; elite veterans (e.g., 34yo with top stats) land around €55M–€75M
    if age <= 25:
        youth_peak = 1.05 if 17 <= age <= 23 else 0.98
        target_anchor = (35_000_000.0 + (quality_score ** 1.35) * 165_000_000.0) * youth_peak
    elif age <= 29:
        prime_decay = 1.0 - (age - 25) * 0.06
        target_anchor = (32_000_000.0 + (quality_score ** 1.3) * 115_000_000.0) * prime_decay
    else:
        # Rapid veteran depreciation (30 -> 34+): even top stats/PR cap around €55M-€75M
        age_over_30 = age - 30.0
        veteran_cap = max(32_000_000.0, 82_000_000.0 - age_over_30 * 3_500_000.0)
        target_anchor = 27_500_000.0 + (quality_score ** 1.15) * (veteran_cap - 27_500_000.0)

    # Blend 35% Random Forest signal + 65% calibrated market anchor, scaled by club reputation
    blended = (0.35 * rf_base + 0.65 * target_anchor) * club_mult

    # Hard lower floor (€25M–€30M depending on club/reputation)
    min_floor = 25_000_000.0 + pr_norm * 5_000_000.0
    final_value = max(min_floor, blended)

    # Keep 33+ veterans within realistic €55M–€75M ceiling even at max stats/club
    if age >= 33 and quality_score >= 0.75:
        final_value = float(np.clip(final_value, 55_000_000.0, 75_000_000.0))

    return round(float(final_value), 2)
