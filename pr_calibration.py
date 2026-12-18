CLUB_LEVEL_MULTIPLIERS = {
    1: 1.15,
    2: 1.08,
    3: 1.03,
    4: 1.00,
    5: 0.92,
    6: 0.85,
}

def calibrate_prediction(predicted_eur: float, player_context: dict) -> float:
    base = max(0.0, float(predicted_eur))
    if base == 0.0:
        return 0.0

    club_level = int(round(float(player_context.get("club_competitive_level", 4))))
    club_mult = CLUB_LEVEL_MULTIPLIERS.get(club_level, 1.0)

    pr = float(player_context.get("player_reputation", 5.0))
    pr_mult = max(0.80, min(1.25, 1.0 + (pr - 5.0) * 0.03))

    return round(base * club_mult * pr_mult, 2)
