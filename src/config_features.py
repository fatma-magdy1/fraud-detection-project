CORE_FEATURES = [
    "amt", "category", "hour", "day_of_week", "is_night",
    "prev_mean_amt", "time_since_prev_h", "amt_ratio_to_prev_mean",
]
EXTENDED_EXTRA = ["age", "gender", "state", "city_pop", "lat", "long", "merch_lat", "merch_long"]
EXTENDED_FEATURES = CORE_FEATURES + EXTENDED_EXTRA

CATEGORICAL = ["category", "gender", "state"]
VAL_DAYS = 90