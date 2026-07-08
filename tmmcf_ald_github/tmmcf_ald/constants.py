"""Constants used by the TMMCF-ALD implementation."""

DISEASE_CLASSES = ["Healthy", "Apple Scab", "Cedar Apple Rust", "Black Rot"]
SEVERITY_CLASSES = ["Mild", "Moderate", "Severe"]
ENV_VARIABLES = ["T", "RH", "RF", "LW", "SM", "SR", "WS"]
ENV_DAYS = 14
MEDIATORS = [
    "Chlorophyll Degradation Index",
    "Water Stress Index",
    "Fungal Growth Susceptibility",
    "Thermal Stress Response",
    "Nutrient Imbalance Indicator",
]
MEDIATOR_SYMBOLS = ["CDI", "WSI", "FGS", "TSR", "NII"]
MODERATOR_COLUMNS = [
    "apple_cultivar",
    "leaf_age",
    "season",
    "orchard_location",
    "irrigation_strategy",
    "pesticide_treatment_history",
    "image_acquisition_conditions",
]

LABEL_ALIASES = {
    "healthy": 0,
    "apple scab": 1,
    "apple_scab": 1,
    "applescab": 1,
    "apple___apple_scab": 1,
    "scab": 1,
    "cedar apple rust": 2,
    "cedar_apple_rust": 2,
    "cedar apple rust": 2,
    "cedar rust": 2,
    "apple___cedar_apple_rust": 2,
    "black rot": 3,
    "black_rot": 3,
    "blackrot": 3,
    "apple___black_rot": 3,
}

SEVERITY_ALIASES = {
    "mild": 0,
    "moderate": 1,
    "severe": 2,
}
