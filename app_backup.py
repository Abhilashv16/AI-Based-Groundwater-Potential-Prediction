from pathlib import Path

import joblib
import streamlit as st
import numpy as np
import pandas as pd
from xai.explainability import GroundwaterSHAP

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "groundwater_lightgbm.pkl"

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "feature_engineering"
    / "groundwater_feature_engineered_2025.csv"
)

st.set_page_config(
    page_title="Groundwater Potential Prediction",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM DASHBOARD THEME
# ============================================================

st.markdown("""
<style>

/* ============================================================
   0. FORCE LIGHT SCHEME
============================================================ */

:root,
.stApp {
    color-scheme: light !important;
}


/* ============================================================
   1. MAIN APPLICATION
============================================================ */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stBottom"] {
    background-color: #EAF4F8 !important;
}

[data-testid="stHeader"] * {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}


/* ============================================================
   2. SIDEBAR (plain navigation text, no highlight boxes)
============================================================ */

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] {
    background-color: #102A43 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #2F5575 !important;
}

[data-testid="stSidebar"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Navigation items: no box, no background, in any state */
[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label:hover,
[data-testid="stSidebar"] [role="radiogroup"] label:focus,
[data-testid="stSidebar"] [role="radiogroup"] label:active,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [role="radiogroup"] label > div,
[data-testid="stSidebar"] [role="radiogroup"] label > div:hover,
[data-testid="stSidebar"] [role="radiogroup"] label [data-testid="stMarkdownContainer"] {
    background-color: transparent !important;
    background: transparent !important;
    box-shadow: none !important;
    outline: none !important;
    border-radius: 0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 4px 0 !important;
    border: none !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Selected item is shown only by bolder text */
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    font-weight: 700 !important;
}


/* ============================================================
   3. MAIN HEADINGS AND TEXT
============================================================ */

[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] h5,
[data-testid="stAppViewContainer"] h6 {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li {
    color: #334E68 !important;
    -webkit-text-fill-color: #334E68 !important;
}

[data-testid="stAppViewContainer"] strong,
[data-testid="stAppViewContainer"] b {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

[data-testid="stAppViewContainer"] a {
    color: #087E8B !important;
    -webkit-text-fill-color: #087E8B !important;
}

[data-testid="stAppViewContainer"] a:hover {
    color: #05616B !important;
    -webkit-text-fill-color: #05616B !important;
}


/* ============================================================
   4. CARDS AND CONTAINERS
============================================================ */

[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D5E5ED !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stVerticalBlockBorderWrapper"]
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: transparent !important;
}


/* ============================================================
   5. BUTTONS
============================================================ */

.stButton > button,
.stFormSubmitButton > button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stLinkButton"] a,
.stLinkButton a {
    background-color: #087E8B !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: 1px solid #087E8B !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: background-color 0.2s ease;
}

.stButton > button *,
.stFormSubmitButton > button *,
[data-testid="stFormSubmitButton"] button *,
[data-testid="stLinkButton"] a *,
.stLinkButton a * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stLinkButton"] a:hover,
.stLinkButton a:hover {
    background-color: #05616B !important;
    border-color: #05616B !important;
}

.stButton > button:focus,
.stFormSubmitButton > button:focus,
[data-testid="stFormSubmitButton"] button:focus,
[data-testid="stLinkButton"] a:focus {
    outline: 2px solid #56B4C0 !important;
    outline-offset: 2px;
}


/* ============================================================
   6. INPUT FIELDS
============================================================ */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stDateInput input,
[data-baseweb="input"],
[data-baseweb="input"] input,
[data-baseweb="base-input"] {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    border-color: #9BB7C8 !important;
    border-radius: 6px;
}

[data-baseweb="input"] {
    border: 1px solid #9BB7C8 !important;
}

[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border-color: #9BB7C8 !important;
}

[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

[data-baseweb="select"] svg {
    fill: #123B5D !important;
    color: #123B5D !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-baseweb="menu"] ul {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] *,
[data-baseweb="popover"] li,
[data-baseweb="popover"] li * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] [aria-selected="true"] {
    background-color: #DCEBFA !important;
}

.stNumberInput button {
    color: #123B5D !important;
    background-color: #FFFFFF !important;
    border-color: #9BB7C8 !important;
}

.stNumberInput button svg {
    fill: #123B5D !important;
    color: #123B5D !important;
}

.stNumberInput button:hover {
    background-color: #DCEBFA !important;
}

.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stTextArea label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] * {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
    font-weight: 600;
}


/* ============================================================
   7. METRICS AND DATAFRAMES
============================================================ */

[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D5E5ED;
    padding: 15px;
    border-radius: 10px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #486581 !important;
    -webkit-text-fill-color: #486581 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D5E5ED;
    border-radius: 10px;
}

[data-testid="stArrowVegaLiteChart"],
[data-testid="stDeckGlJsonChart"] {
    background-color: #FFFFFF !important;
    border-radius: 10px;
}


/* ============================================================
   8. DIVIDERS, CAPTIONS, ALERTS AND SPINNER
============================================================ */

hr {
    border-color: #B8D5E2 !important;
}

.stCaption,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #486581 !important;
    -webkit-text-fill-color: #486581 !important;
}

[data-testid="stSpinner"],
[data-testid="stSpinner"] * {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

[data-testid="stAlert"] *,
[data-testid="stException"] * {
    color: #5C1A1A !important;
    -webkit-text-fill-color: #5C1A1A !important;
}


/* ============================================================
   9. DEVELOPER AVATARS
============================================================ */

.developer-avatar {
    width: 65px;
    height: 65px;
    border-radius: 50%;
    background-color: #DCEBFA;
    color: #174A7E !important;
    -webkit-text-fill-color: #174A7E !important;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    font-weight: 700;
    border: 2px solid #B5D1ED;
    margin-bottom: 10px;
}


/* ============================================================
   10. DEVELOPER ROLE BADGES
============================================================ */

.developer-role {
    display: inline-block;
    padding: 7px 14px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    margin: 5px 0 12px 0;
}

.lead-role {
    background-color: #D9F3E5 !important;
    color: #146B3A !important;
    -webkit-text-fill-color: #146B3A !important;
    border: 1px solid #A8DFC0;
}

.member-role {
    background-color: #DCEBFA !important;
    color: #174A7E !important;
    -webkit-text-fill-color: #174A7E !important;
    border: 1px solid #B5D1ED;
}


/* ============================================================
   11. PREDICTION CATEGORY BOXES (home page)
============================================================ */

.st-key-high_potential,
.st-key-high_potential[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #D9F3E5 !important;
    border: 1px solid #A8DFC0 !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-medium_potential,
.st-key-medium_potential[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFF3CD !important;
    border: 1px solid #F0D98C !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-low_potential,
.st-key-low_potential[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FCE4E4 !important;
    border: 1px solid #E8B5B5 !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-high_potential [data-testid="stVerticalBlockBorderWrapper"],
.st-key-medium_potential [data-testid="stVerticalBlockBorderWrapper"],
.st-key-low_potential [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: transparent !important;
    border: none !important;
}

.st-key-high_potential h1,
.st-key-high_potential h2,
.st-key-high_potential h3,
.st-key-medium_potential h1,
.st-key-medium_potential h2,
.st-key-medium_potential h3,
.st-key-low_potential h1,
.st-key-low_potential h2,
.st-key-low_potential h3 {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
    font-weight: 700 !important;
}

.st-key-high_potential p,
.st-key-medium_potential p,
.st-key-low_potential p {
    color: #334E68 !important;
    -webkit-text-fill-color: #334E68 !important;
}


/* ============================================================
   12. HOME PAGE NAVIGATION HINT (small colored box)
============================================================ */

.st-key-prediction_navigation,
.st-key-prediction_navigation[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #DCEBFA !important;
    border: 1px solid #B5D1ED !important;
    border-radius: 10px !important;
    padding: 12px 18px !important;
}

.st-key-prediction_navigation p,
.st-key-prediction_navigation strong,
.st-key-prediction_navigation span {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
}


/* ============================================================
   13. PREDICTION RESULT BOX (colored by class) + PILL
============================================================ */

.st-key-result_high,
.st-key-result_high[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #D9F3E5 !important;
    border: 1px solid #A8DFC0 !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-result_medium,
.st-key-result_medium[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFF3CD !important;
    border: 1px solid #F0D98C !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-result_low,
.st-key-result_low[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FCE4E4 !important;
    border: 1px solid #E8B5B5 !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-result_other,
.st-key-result_other[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #DCEBFA !important;
    border: 1px solid #B5D1ED !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-result_high [data-testid="stVerticalBlockBorderWrapper"],
.st-key-result_medium [data-testid="stVerticalBlockBorderWrapper"],
.st-key-result_low [data-testid="stVerticalBlockBorderWrapper"],
.st-key-result_other [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: transparent !important;
    border: none !important;
}

.st-key-result_high h1, .st-key-result_high h2, .st-key-result_high h3,
.st-key-result_medium h1, .st-key-result_medium h2, .st-key-result_medium h3,
.st-key-result_low h1, .st-key-result_low h2, .st-key-result_low h3,
.st-key-result_other h1, .st-key-result_other h2, .st-key-result_other h3 {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
    font-weight: 700 !important;
}

.st-key-result_high p, .st-key-result_high strong,
.st-key-result_medium p, .st-key-result_medium strong,
.st-key-result_low p, .st-key-result_low strong,
.st-key-result_other p, .st-key-result_other strong {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

.result-pill {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 14px;
    font-weight: 700;
    margin: 4px 0 10px 0;
}

.pill-high {
    background-color: #146B3A !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.pill-medium {
    background-color: #8A5A00 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.pill-low {
    background-color: #A12A2A !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.pill-other {
    background-color: #174A7E !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}


/* ============================================================
   14. PREDICTION LIMITATION BOX
============================================================ */

.st-key-prediction_limitation,
.st-key-prediction_limitation[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFF3CD !important;
    border: 1px solid #F0D98C !important;
    border-radius: 10px !important;
    padding: 18px !important;
}

.st-key-prediction_limitation [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: transparent !important;
    border: none !important;
}

.st-key-prediction_limitation p {
    color: #4A3500 !important;
    -webkit-text-fill-color: #4A3500 !important;
}

.limitation-pill {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    margin: 0 0 10px 0;
    background-color: #8A5A00 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. MODEL LOADING
# ============================================================

def find_model(obj, visited=None):
    """Recursively locate a trained classifier. NOT cached."""

    if visited is None:
        visited = set()

    obj_id = id(obj)

    if obj_id in visited:
        return None

    visited.add(obj_id)

    # Identify trained classifier
    if (
        callable(getattr(obj, "predict", None))
        and callable(getattr(obj, "predict_proba", None))
        and hasattr(obj, "classes_")
    ):
        return obj

    # Search dictionary values
    if isinstance(obj, dict):

        preferred_keys = [
            "model",
            "classifier",
            "estimator",
            "lightgbm_model"
        ]

        for key in preferred_keys:
            if key in obj:
                result = find_model(obj[key], visited)
                if result is not None:
                    return result

        for value in obj.values():
            result = find_model(value, visited)
            if result is not None:
                return result

    # Search lists and tuples
    elif isinstance(obj, (list, tuple)):

        for value in obj:
            result = find_model(value, visited)
            if result is not None:
                return result

    return None


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    saved_object = joblib.load(MODEL_PATH)

    model = find_model(saved_object)

    if model is None:

        raise ValueError(
            "Unable to load a compatible trained classifier."
        )

    if isinstance(saved_object, dict):

        background_data = saved_object.get(
            "shap_background"
        )

        feature_names = saved_object.get(
            "features"
        )

    else:

        background_data = None
        feature_names = None

    if feature_names is None:

        feature_names = get_model_features(model)

    shap_explainer = None
    shap_error = None

    if background_data is not None:

        try:

            background_data = pd.DataFrame(
                background_data
            ).copy()

            background_data = background_data[
                feature_names
            ]

            shap_explainer = GroundwaterSHAP(
                model=model,
                background_data=background_data,
                feature_names=feature_names
            )

        except Exception as error:

            shap_error = str(error)

    else:

        shap_error = (
            "SHAP background data is missing. "
            "Retrain the model using the updated train.py."
        )

    return (
        model,
        shap_explainer,
        background_data,
        shap_error
    )



# ============================================================
# 4. INTERNAL FEATURE SOURCE LOADING
# ============================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            "Required prediction dataset could not be located."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "Station Code",
        "Latitude",
        "Longitude",
        "Monitoring Date",
        "Ground Water Level",
        "District",
        "Block"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Required dataset columns are missing: "
            + ", ".join(missing_columns)
        )

    df["Monitoring Date"] = pd.to_datetime(
        df["Monitoring Date"],
        errors="coerce"
    )

    numeric_columns = [
        "Latitude",
        "Longitude",
        "Ground Water Level"
    ]

    optional_numeric_columns = [
        "elevation_m",
        "slope_degrees",
        "rainfall_30d_total_mm"
    ]

    for column in numeric_columns + optional_numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=required_columns
    ).copy()

    for column in [
        "Station Code",
        "District",
        "Block"
    ]:

        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
        )

    df = df[
        df["Latitude"].between(-90, 90)
        & df["Longitude"].between(-180, 180)
        & (df["Station Code"] != "")
        & (df["District"] != "")
        & (df["Block"] != "")
    ].copy()

    if df.empty:

        raise ValueError(
            "No valid records are available in the dataset."
        )

    df = df.sort_values(
        ["Station Code", "Monitoring Date"]
    ).reset_index(drop=True)

    return df


# ============================================================
# 5. HAVERSINE DISTANCE
# ============================================================

def haversine(lat1, lon1, lat2, lon2):

    earth_radius = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    distance = (
        2
        * earth_radius
        * np.arcsin(np.sqrt(a))
    )

    return distance


# ============================================================
# 6. MODEL FEATURE EXTRACTION
# ============================================================

def get_model_features(model):

    if hasattr(model, "booster_"):

        features = list(model.booster_.feature_name())

    elif hasattr(model, "feature_names_in_"):

        features = list(model.feature_names_in_)

    elif hasattr(model, "feature_name_"):

        features = list(model.feature_name_)

    else:

        raise ValueError(
            "Unable to retrieve trained model feature names."
        )

    if not features:

        raise ValueError(
            "The trained model contains no feature names."
        )

    if len(features) != len(set(features)):

        raise ValueError(
            "Duplicate feature names detected in the model."
        )

    return features


# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

def build_prediction_features(
    station_data,
    latitude,
    longitude,
    district,
    block,
    prediction_date
):

    station_data = (
        station_data
        .sort_values("Monitoring Date")
        .copy()
    )

    if station_data.empty:

        raise ValueError(
            "No historical records are available."
        )

    latest_record = station_data.iloc[-1]

    history = (
        station_data["Ground Water Level"]
        .astype(float)
        .to_numpy()
    )

    if len(history) == 0:

        raise ValueError(
            "Unable to construct prediction features."
        )

    lag_1 = history[-1]

    lag_2 = history[-2] if len(history) >= 2 else np.nan

    lag_3 = history[-3] if len(history) >= 3 else np.nan

    previous_change = (
        lag_1 - lag_2
        if len(history) >= 2
        else np.nan
    )

    rolling_mean_3 = np.mean(history[-3:])

    rolling_mean_6 = np.mean(history[-6:])

    rolling_std_3 = (
        np.std(history[-3:], ddof=1)
        if len(history) >= 2
        else np.nan
    )

    days_since_previous = (
        prediction_date
        - latest_record["Monitoring Date"]
    ).days

    if days_since_previous < 0:

        raise ValueError(
            "Prediction date cannot precede the latest measurement."
        )

    month = prediction_date.month

    month_sin = np.sin(2 * np.pi * month / 12)

    month_cos = np.cos(2 * np.pi * month / 12)

    input_features = {

        "Latitude": latitude,

        "Longitude": longitude,

        "elevation_m": latest_record.get("elevation_m", np.nan),

        "slope_degrees": latest_record.get("slope_degrees", np.nan),

        "month_sin": month_sin,

        "month_cos": month_cos,

        "gw_level_lag_1": lag_1,

        "gw_level_lag_2": lag_2,

        "gw_level_lag_3": lag_3,

        "gw_level_previous_change": previous_change,

        "gw_rolling_mean_3": rolling_mean_3,

        "gw_rolling_mean_6": rolling_mean_6,

        "gw_rolling_std_3": rolling_std_3,

        "gw_level_rolling_mean_3": rolling_mean_3,

        "gw_level_rolling_mean_6": rolling_mean_6,

        "gw_level_rolling_std_3": rolling_std_3,

        "days_since_previous_measurement": days_since_previous,

        "rainfall_30d_total_mm": latest_record.get(
            "rainfall_30d_total_mm",
            np.nan
        ),

        "District": district,

        "Block": block
    }

    return (
        input_features,
        latest_record,
        history
    )


# ============================================================
# 8. PREPARE LIGHTGBM INPUT
# ============================================================

def prepare_model_input(
    model,
    input_features,
    feature_names
):

    X = pd.DataFrame([input_features])

    missing_features = [
        feature
        for feature in feature_names
        if feature not in X.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing model features: "
            + ", ".join(missing_features)
        )

    X = X[feature_names].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    categorical_features = [
        feature
        for feature in feature_names
        if feature in ["District", "Block"]
    ]

    booster = getattr(model, "booster_", None)

    pandas_categories = (
        getattr(booster, "pandas_categorical", None)
        if booster is not None
        else None
    )

    if categorical_features:

        if pandas_categories is not None:

            if len(pandas_categories) != len(categorical_features):

                raise ValueError(
                    "Categorical model metadata is inconsistent. "
                    "Check the training and prediction pipelines."
                )

            for column, categories in zip(
                categorical_features,
                pandas_categories
            ):

                value = X[column].iloc[0]

                if value not in categories:

                    raise ValueError(
                        f"Unsupported selection for {column}. "
                        "Choose another available location."
                    )

                X[column] = pd.Categorical(
                    X[column],
                    categories=categories
                )

        else:

            for column in categorical_features:

                X[column] = X[column].astype("category")

    return X


# ============================================================
# 9. PREDICTION FUNCTION
# ============================================================

def predict_groundwater(
    model,
    df,
    latitude,
    longitude,
    district,
    block
):

    if not -90 <= latitude <= 90:

        raise ValueError(
            "Latitude must be between -90 and 90."
        )

    if not -180 <= longitude <= 180:

        raise ValueError(
            "Longitude must be between -180 and 180."
        )

    station_locations = (
        df.sort_values("Monitoring Date")
        .groupby("Station Code", as_index=False)
        .agg({
            "Latitude": "last",
            "Longitude": "last"
        })
    )

    if station_locations.empty:

        raise ValueError(
            "No reference locations are available."
        )

    station_locations["distance_km"] = haversine(
        latitude,
        longitude,
        station_locations["Latitude"].to_numpy(),
        station_locations["Longitude"].to_numpy()
    )

    nearest_index = station_locations["distance_km"].idxmin()

    nearest_station = station_locations.loc[nearest_index]

    station_code = nearest_station["Station Code"]

    distance_km = float(nearest_station["distance_km"])

    station_data = df[
        df["Station Code"] == station_code
    ].sort_values("Monitoring Date").copy()

    if station_data.empty:

        raise ValueError(
            "Unable to identify a suitable reference location."
        )

    prediction_date = pd.Timestamp.now().normalize()

    (
        input_features,
        latest_record,
        history
    ) = build_prediction_features(
        station_data,
        latitude,
        longitude,
        district,
        block,
        prediction_date
    )

    feature_names = get_model_features(model)

    X_input = prepare_model_input(
        model,
        input_features,
        feature_names
    )

    prediction = model.predict(X_input)[0]

    probabilities = model.predict_proba(X_input)[0]

    classes = model.classes_

    if len(classes) != len(probabilities):

        raise ValueError(
            "Model classes and prediction probabilities do not match."
        )

    if not np.all(np.isfinite(probabilities)):

        raise ValueError(
            "The model returned invalid prediction probabilities."
        )

    probability_dict = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }

    
    if not np.isclose(
        sum(probability_dict.values()),
        1.0,
        atol=1e-5
    ):

        raise ValueError(
            "Prediction probabilities do not sum to 1."
        )

    return {

        "prediction": str(prediction),

        "probabilities": probability_dict,

        "distance_km": distance_km,

        "reference_latitude": float(
            nearest_station["Latitude"]
        ),

        "reference_longitude": float(
            nearest_station["Longitude"]
        ),

        "prediction_date": prediction_date,

        "target_latitude": latitude,

        "target_longitude": longitude,

        "selected_district": district,

        "selected_block": block,

        "model_input": X_input.copy()
    }



# ============================================================
# 10. HOME PAGE
# ============================================================

def home_page():

    st.title("AI-Based Groundwater Potential Prediction")

    st.write(
        "An intelligent framework for groundwater "
        "potential assessment."
    )

    st.divider()

    st.header("Project Overview")

    st.write(
        """
        Groundwater is an important natural resource that
        supports domestic, agricultural and industrial needs.

        This project develops an Artificial Intelligence-based
        framework to estimate groundwater potential across
        different geographical locations.

        The application uses a LightGBM machine learning
        classifier to categorize groundwater potential
        into High, Medium and Low classes.
        """
    )

    st.divider()

    st.header("Project Objective")

    st.write(
        """
        To develop a machine learning framework capable of
        identifying groundwater potential across different
        geographical locations, including areas without
        direct reference locations.
        """
    )

    st.divider()

    st.header("Project Goals")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Geographical Assessment")

        st.write(
            """
            Evaluate groundwater potential using
            geographical and environmental characteristics.
            """
        )

        st.subheader("Potential Classification")

        st.write(
            """
            Categorize locations into High, Medium
            and Low groundwater potential.
            """
        )

    with col2:

        st.subheader("Machine Learning")

        st.write(
            """
            Apply LightGBM classification for
            groundwater potential prediction.
            """
        )

        st.subheader("Location-Based Prediction")

        st.write(
            """
            Allow users to enter geographical coordinates
            and obtain a prediction for the selected location.
            """
        )

    st.divider()

    st.header("Machine Learning Model")

    st.subheader("LightGBM Classifier")

    st.write(
        """
        LightGBM is a gradient boosting framework that
        uses decision-tree-based learning algorithms.

        It is designed for efficient training and
        prediction on structured inputs.
        
        Currently only available for 327 stations near the bangalore region.
        """
    )

    st.markdown(
        """
        **Key characteristics:**

        - Gradient boosting architecture
        - Decision-tree-based learning
        - Efficient model training
        - Support for classification tasks
        - Probability-based predictions
        """
    )

    st.divider()

    st.header("Prediction Categories")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True, key="high_potential"):

            st.subheader("High Potential")

            st.write(
                "The model identifies the location "
                "as having high groundwater potential."
            )

    with col2:

        with st.container(border=True, key="medium_potential"):

            st.subheader("Medium Potential")

            st.write(
                "The model identifies the location "
                "as having medium groundwater potential."
            )

    with col3:

        with st.container(border=True, key="low_potential"):

            st.subheader("Low Potential")

            st.write(
                "The model identifies the location "
                "as having low groundwater potential."
            )

    st.divider()

    st.header("Prediction Methodology")

    st.markdown(
        """
        1. The user enters geographical coordinates.
        2. The application identifies the nearest
           available reference location.
        3. The required geographical and model features
           are prepared internally.
        4. Features are arranged according to the
           trained LightGBM model.
        5. The model generates a groundwater potential
           classification.
        6. The application displays the predicted class
           and its associated probabilities.
        """
    )

    st.divider()

    st.header("Model Evaluation")

    st.write(
        """
        The classification model can be evaluated
        using standard machine learning metrics.
        """
    )

    st.markdown(
        """
        - Accuracy
        - Precision
        - Recall
        - F1-score
        - Confusion Matrix
        """
    )

    st.divider()

    st.header("Application Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            "**Project:** AI-Based Groundwater Potential Prediction"
        )

        st.write(
            "**Algorithm:** LightGBM Classifier"
        )

    with col2:

        st.write(
            "**Application Framework:** Streamlit"
        )

        st.write(
            "**Prediction Type:** Multiclass Classification"
        )

    st.divider()

    # Small colored box instead of a large subheading
    with st.container(key="prediction_navigation"):

        st.markdown(
            "Navigate to Groundwater Prediction to estimate "
            "groundwater potential for a selected location."
        )


# ============================================================
# 11. PREDICTION RESULT DISPLAY
# ============================================================

def display_prediction_result(result):

    st.divider()

    st.subheader("Prediction Result")
    prediction = result["prediction"]

    level = prediction.strip().lower()

    if level not in ("high", "medium", "low"):
        level = "other"

    with st.container(border=True, key=f"result_{level}"):

        st.subheader("Prediction Result")

        st.markdown(
            f'<span class="result-pill pill-{level}">'
            f'{prediction} Groundwater Potential</span>',
            unsafe_allow_html=True
        )

        st.write(
            f"Predicted Groundwater Potential: **{prediction}**"
        )

    st.metric(
        "Prediction Date",
        result["prediction_date"].strftime("%d %B %Y")
    )

    st.divider()

    st.subheader("Location Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            "**Selected District:**",
            result["selected_district"]
        )

        st.write(
            "**Selected Block:**",
            result["selected_block"]
        )

        st.write(
            "**Latitude:**",
            f'{result["target_latitude"]:.6f}'
        )

    with col2:

        st.write(
            "**Longitude:**",
            f'{result["target_longitude"]:.6f}'
        )

        st.write(
            "**Distance from Reference Location:**",
            f'{result["distance_km"]:.2f} km'
        )

    st.divider()

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({

        "Class": list(result["probabilities"].keys()),

        "Probability (%)": [
            value * 100
            for value in result["probabilities"].values()
        ]
    })

    st.bar_chart(
        probability_df.set_index("Class")
    )

    st.dataframe(
        probability_df.style.format({
            "Probability (%)": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Location Map")

    map_data = pd.DataFrame({

        "latitude": [
            result["target_latitude"],
            result["reference_latitude"]
        ],

        "longitude": [
            result["target_longitude"],
            result["reference_longitude"]
        ]

    })

    st.map(
        map_data,
        latitude="latitude",
        longitude="longitude"
    )

    st.caption(
        "The map displays the selected location "
        "and its nearest reference location."
    )

    st.divider()

    with st.container(border=True, key="prediction_limitation"):

        st.markdown(
            '<span class="limitation-pill">Prediction Limitation</span>',
            unsafe_allow_html=True
        )

        st.write(
            "This estimate uses the nearest available reference "
            "location to support prediction."
        )

        st.write(
            "It is a model-generated classification and should "
            "not be treated as a direct field assessment."
        )

        st.write(
            "The displayed class probabilities are the model's "
            "predicted probabilities. They should not be "
            "interpreted as calibrated confidence estimates "
            "unless probability calibration has been evaluated."
        )
# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

def display_shap_explanation(
    result,
    shap_explainer,
    background_data,
    shap_error=None
):

    st.divider()

    st.header("Model Explainability (SHAP)")

    st.write(
        "SHAP explains how the input environmental and "
        "geographical features influence the model prediction."
    )

    if shap_explainer is None:

        st.warning(
            "SHAP explanations are currently unavailable."
        )

        if shap_error:
            st.caption(shap_error)

        return

    try:

        prediction_data = result["model_input"]

        prediction = result["prediction"]

        model_classes = [
            str(label)
            for label in shap_explainer.model.classes_
        ]

        if prediction not in model_classes:

            st.warning(
                "Unable to match the predicted class "
                "with the model's class order."
            )

            return

        class_index = model_classes.index(prediction)

        # ----------------------------------------------------
        # 1. GLOBAL FEATURE IMPORTANCE
        # ----------------------------------------------------

        st.subheader("1. Global Feature Importance")

        st.caption(
            "Average absolute SHAP values across the training "
            "background dataset. Higher values indicate greater "
            "influence on model output."
        )

        global_importance = shap_explainer.global_importance(
            background_data
        )

        st.dataframe(
            global_importance.style.format({
                "Importance": "{:.6f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            global_importance.set_index("Feature")["Importance"],
            horizontal=True
        )

        # ----------------------------------------------------
        # 2. INDIVIDUAL PREDICTION EXPLANATION
        # ----------------------------------------------------

        st.divider()

        st.subheader("2. Individual Prediction Explanation")

        st.write(
            f"Predicted class: **{prediction} Groundwater Potential**"
        )

        local_explanation = shap_explainer.local_explanation(
            prediction_data,
            class_index=class_index
        )

        st.dataframe(
            local_explanation[
                [
                    "Feature",
                    "Feature Value",
                    "SHAP Value",
                    "Impact"
                ]
            ].style.format({
                "SHAP Value": "{:.6f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # 3. POSITIVE AND NEGATIVE CONTRIBUTIONS
        # ----------------------------------------------------

        st.divider()

        st.subheader("3. Feature Contribution Analysis")

        positive = local_explanation[
            local_explanation["SHAP Value"] > 0
        ]

        negative = local_explanation[
            local_explanation["SHAP Value"] < 0
        ]

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Positive Contributions**")

            if not positive.empty:

                st.dataframe(
                    positive[
                        ["Feature", "SHAP Value"]
                    ].style.format({
                        "SHAP Value": "{:.6f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No positive contributions.")

        with col2:

            st.markdown("**Negative Contributions**")

            if not negative.empty:

                st.dataframe(
                    negative[
                        ["Feature", "SHAP Value"]
                    ].style.format({
                        "SHAP Value": "{:.6f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No negative contributions.")

        # ----------------------------------------------------
        # 4. LOCAL CONTRIBUTION CHART
        # ----------------------------------------------------

        st.divider()

        st.subheader("4. Individual SHAP Contribution Chart")

        chart_data = (
            local_explanation
            .sort_values("SHAP Value")
            .set_index("Feature")["SHAP Value"]
        )

        st.bar_chart(
            chart_data,
            horizontal=True
        )

        st.caption(
            "Positive SHAP values increase the selected class's "
            "raw model score. Negative SHAP values decrease it. "
            "These values do not represent direct changes in "
            "groundwater level or probability percentages."
        )

    except Exception as error:

        st.error(
            "Unable to generate SHAP explanations."
        )

        st.caption(f"Technical details: {error}")

# ============================================================
# 12. GROUNDWATER PREDICTION PAGE
# ============================================================

def prediction_page(
    model,
    df,
    shap_explainer=None,
    background_data=None,
    shap_error=None
):

    st.title("Groundwater Potential Prediction")

    st.write(
        "Enter geographical information to estimate "
        "groundwater potential."
    )

    st.divider()

    district_options = sorted(
        df["District"].unique().tolist()
    )

    with st.form("prediction_form"):

        st.subheader("Location Information")

        col1, col2 = st.columns(2)

        with col1:

            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=13.0,
                format="%.6f"
            )

        with col2:

            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=77.5,
                format="%.6f"
            )

        district = st.selectbox(
            "District",
            district_options
        )

        block_options = sorted(
            df.loc[
                df["District"] == district,
                "Block"
            ].unique().tolist()
        )

        block = st.selectbox(
            "Block",
            block_options
        )

        submitted = st.form_submit_button(
            "Predict Groundwater Potential",
            use_container_width=True
        )

    if submitted:

        st.session_state.pop("prediction_result", None)

        with st.spinner("Analyzing the selected location..."):

            try:

                result = predict_groundwater(
                    model=model,
                    df=df,
                    latitude=latitude,
                    longitude=longitude,
                    district=district,
                    block=block
                )

                st.session_state["prediction_result"] = result

            except Exception as error:

                st.error(
                    "Prediction could not be completed."
                )

                st.caption(
                    f"Technical details: {error}"
                )

    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        display_prediction_result(result)
        display_shap_explanation(
            result=result,shap_explainer=shap_explainer,background_data=background_data,shap_error=shap_error)


# ============================================================
# 13. DEVELOPERS PAGE
# ============================================================

def developers_page():

    st.title("Development Team")

    st.write(
        "Meet the team behind AI-Based Groundwater "
        "Potential Prediction."
    )

    st.divider()

    developers = [

        {
            "name": "ABHILASH V",
            "usn": "1MJ24AI002",
            "role": "Lead Developer",
            "email": "abhilashv142@gmail.com",
            "github": "https://github.com/Abhilashv16",
            "linkedin": "https://www.linkedin.com/in/abhilash-v-114418307/"
        },

        {
            "name": "MODEEN PATEL",
            "usn": "1MJ24AI033",
            "role": "Developer",
            "email": "modinpatel88@gmail.com",
            "github": "https://github.com/Modeenpatel",
            "linkedin": "https://www.linkedin.com/in/modin-patel-79542933b/"
        },

        {
            "name": "KUSHAL M",
            "usn": "1MJ24AI027",
            "role": "Developer",
            "email": "kushalmahee@gmail.com",
            "github": "https://github.com/kushalmahee-debug",
            "linkedin": "https://www.linkedin.com/in/kushal-mahee-55b777452/"
        },

        {
            "name": "PRAJWAL GOWDA P",
            "usn": "1MJ24AI045",
            "role": "Developer",
            "email": "prajwalgowdanvn9@gmail.com",
            "github": "https://github.com/Prajwalgowdapnvn",
            "linkedin": "https://www.linkedin.com/in/prajwalgowda-prakash-37392b336/"
        }

    ]

    for i in range(0, len(developers), 2):

        columns = st.columns(2)

        for column, developer in zip(
            columns,
            developers[i:i + 2]
        ):

            with column:

                with st.container(border=True):

                    initials = "".join(
                        word[0]
                        for word in developer["name"].split()[:2]
                    )

                    avatar_col, details_col = st.columns([1, 3])

                    with avatar_col:

                        st.markdown(
                            f"""
                            <div class="developer-avatar">
                                {initials}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    with details_col:

                        st.subheader(developer["name"])

                        st.caption(f"USN: {developer['usn']}")

                        if developer["role"] == "Lead Developer":

                            st.markdown(
                                """
                                <div class="developer-role lead-role">
                                    Lead Developer
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        else:

                            st.markdown(
                                """
                                <div class="developer-role member-role">
                                    Developer
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                    st.divider()

                    st.markdown(
                        f"**Email:** [{developer['email']}]"
                        f"(mailto:{developer['email']})"
                    )

                    st.write("**Social Profiles**")

                    github_col, linkedin_col = st.columns(2)

                    with github_col:

                        if developer["github"]:

                            st.link_button(
                                "GitHub",
                                developer["github"],
                                use_container_width=True
                            )

                        else:

                            st.caption("GitHub not added")

                    with linkedin_col:

                        if developer["linkedin"]:

                            st.link_button(
                                "LinkedIn",
                                developer["linkedin"],
                                use_container_width=True
                            )

                        else:

                            st.caption("LinkedIn not added")

    st.divider()

    st.subheader("Project Details")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            "**Project:** AI-Based Groundwater Potential Prediction"
        )

        st.write(
            "**Algorithm:** LightGBM Classifier"
        )

    with col2:

        st.write(
            "**Framework:** Streamlit"
        )

        st.write(
            "**Domain:** Artificial Intelligence and Machine Learning"
        )

    st.divider()

    st.caption(
        "Developed as an academic project."
    )


# ============================================================
# 14. MAIN APPLICATION
# ============================================================

def main():

    st.sidebar.title("Groundwater AI")

    st.sidebar.markdown(
        "AI-Based Groundwater Potential Prediction"
    )

    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Groundwater Prediction",
            "Developers"
        ]
    )

    if page == "Developers":

        developers_page()

        return

    if page == "Home":

        home_page()

        return

    try:

        (
            model,
            shap_explainer,
            background_data,
            shap_error
        ) = load_model()

        df = load_dataset()

    except Exception as error:

        st.error(
            "Application initialization failed. "
            "Please check the model and application configuration."
        )

        st.caption(f"Technical details: {error}")

        st.stop()

    if page == "Groundwater Prediction":

        prediction_page(
            model=model,
            df=df,
            shap_explainer=shap_explainer,
            background_data=background_data,
            shap_error=shap_error
        )


# ============================================================
# 15. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()