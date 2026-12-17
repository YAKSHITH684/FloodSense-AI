"""Configuration constants and paths for FloodSense AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IFI_RAW_DIR = RAW_DIR / "ifi"
INDOFLOODS_RAW_DIR = RAW_DIR / "indofloods"
GIS_RAW_DIR = RAW_DIR / "gis"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Coordinate Reference Systems
CRS_GEO = "EPSG:4326"       # WGS 84 geographic coordinates
CRS_PROJECTED = "EPSG:7755" # WGS 84 / India NSF LCC (metric projection for India)

# ML & Classification Configuration
RANDOM_STATE = 42
FLOOD_AREA_THRESHOLD_PCT = 1.0  # Satellite-observed Corrected_Percent_Flooded_Area >= 1.0%

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "elevation_m",
    "slope_deg",
    "rainfall_mm",
    "river_distance_km",
]
CATEGORICAL_FEATURES = ["land_cover"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "flood_label"

# Risk Classification Thresholds (Section 7.5 of Spec.md)
RISK_LOW_MAX = 0.33
RISK_MOD_MAX = 0.66  # <0.33 Low, 0.33..0.6599 Moderate, >=0.66 High

RISK_COLORS = {
    "Low": "#2E7D32",       # Green
    "Moderate": "#EF6C00",  # Orange
    "High": "#C62828",      # Red
}

# ESA WorldCover 10m v200 Class Mapping
WORLDCOVER_CLASSES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}

# Macro-regional spatial blocks for India (used for geographical holdout & spatial CV)
STATE_TO_MACRO_REGION = {
    "Jammu and Kashmir": "North / Himalaya",
    "Ladakh": "North / Himalaya",
    "Himachal Pradesh": "North / Himalaya",
    "Uttarakhand": "North / Himalaya",
    "Punjab": "North / Himalaya",
    "Haryana": "North / Himalaya",
    "Chandigarh": "North / Himalaya",
    "Delhi": "North / Himalaya",
    "Uttar Pradesh": "Indo-Gangetic Plain",
    "Bihar": "Indo-Gangetic Plain",
    "Jharkhand": "East & Delta",
    "West Bengal": "East & Delta",
    "Odisha": "East & Delta",
    "Assam": "Northeast",
    "Arunachal Pradesh": "Northeast",
    "Manipur": "Northeast",
    "Meghalaya": "Northeast",
    "Mizoram": "Northeast",
    "Nagaland": "Northeast",
    "Sikkim": "Northeast",
    "Tripura": "Northeast",
    "Rajasthan": "West & Arid",
    "Gujarat": "West & Arid",
    "Dadra and Nagar Haveli and Daman and Diu": "West & Arid",
    "Maharashtra": "West & Arid",
    "Goa": "West & Arid",
    "Madhya Pradesh": "Central Plateau",
    "Chhattisgarh": "Central Plateau",
    "Andhra Pradesh": "South Peninsula",
    "Telangana": "South Peninsula",
    "Karnataka": "South Peninsula",
    "Kerala": "South Peninsula",
    "Tamil Nadu": "South Peninsula",
    "Puducherry": "South Peninsula",
    "Andaman and Nicobar Islands": "Islands",
    "Lakshadweep": "Islands",
}

# Explicit district name aliases between IFI (LGD/2011+ names) and geoBoundaries ADM2
DISTRICT_ALIASES = {
    "sri potti sriramulu nell*": "sri potti sriramulu nellore",
    "y.s.r.": "kadapa(ysr)",
    "upper dibang valley": "dibang valley",
    "lepa rada": "leparada",
    "south salmara mancachar": "south salmara-mankachar",
    "karbi anglong": "karbi anglong east",
    "west karbi anglong": "karbi anglong west",
    "bametara": "bemetra",
    "aravalli": "aravali",
    "chota udaipur": "chhota udaipur",
    "gurugram": "gurgaon",
    "nuh": "mewat",
    "kalaburagi": "gulbarga",
    "belagavi": "belgaum",
    "bagalkote": "bagalkot",
    "ballari": "bellary",
    "shivamogga": "shimoga",
    "chikkamagaluru": "chikmagalur",
    "bengaluru rural": "bangalore rural",
    "chamarajanagara": "chamarajanagar",
    "tumakuru": "tumkur",
    "mysuru": "mysore",
    "vijayapura": "bijapur",
    "leh": "leh(ladakh)",
    "west nimar": "khargone (west nimar)",
    "east nimar": "khandwa (east nimar)",
    "agar malwa": "agar",
    "sahibzada ajit singh nag*": "sahibzada ajit singh nagar",
    "sri muktsar sahib": "muktsar",
    "hyderabad": "hydrabad",
    "jagitial": "jagtial",
    "jangoan": "jangaon",
    "jogulamba gadwal": "jogulamba",
    "kumuram bheem asifabad": "komaram bheem",
    "medchal malkajgiri": "medchal",
    "ranga reddy": "rangareddy",
    "warangal rural": "warangal r",
    "warangal urban": "warangal u",
    "yadadri bhuvanagiri": "yadadri bhongiri",
    "sipahijala": "sipahijula",
    "amroha": "jyotiba phule nagar",
    "kasganj": "kanshiram nagar",
    "hathras": "mahamaya nagar",
    "prayagraj": "allahabad",
    "bhadohi": "sant ravidas nagar (bhadohi)",
    "shamli": "samli",
    "south twenty four pargan*": "south twenty four parganas",
    "north twenty four pargan*": "north twenty four parganas",
    "purba bardhaman": "barddhaman",
    "paschim bardhaman": "paschim barddhaman",
    "hooghly": "hugli",
    "medinipur west": "paschim medinipur",
    "howrah": "haora",
    "cooch behar": "koch bihar",
    "chengalpattu": "chengalputtu",
}
