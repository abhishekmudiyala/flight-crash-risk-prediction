"""Feature definitions shared by training and inference."""

NUMERIC_FEATURES = [
    "aircraft_age_years",
    "pilot_flight_hours",
    "maintenance_overdue_days",
    "wind_speed_kts",
    "visibility_km",
    "precipitation_mm",
    "passengers",
]

CATEGORICAL_FEATURES = [
    "flight_phase",   # takeoff, climb, cruise, descent, landing
    "aircraft_type",  # narrowbody, widebody, regional, turboprop
    "time_of_day",    # day, night
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "high_risk"

CATEGORY_VALUES = {
    "flight_phase": ["takeoff", "climb", "cruise", "descent", "landing"],
    "aircraft_type": ["narrowbody", "widebody", "regional", "turboprop"],
    "time_of_day": ["day", "night"],
}
