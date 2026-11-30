
import os
from pathlib import Path

import joblib
import streamlit as st
import numpy as np
import pandas as pd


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


# ============================================================
# 2. CUSTOM DASHBOARD THEME
# ============================================================

st.markdown("""
<style>

/* ============================================================
   MAIN APPLICATION
============================================================ */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background-color: #EAF4F8 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* ============================================================
   SIDEBAR
============================================================ */

[data-testid="stSidebar"] {
    background-color: #102A43 !important;
}

/* Sidebar headings and markdown */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
}

/* Sidebar navigation text */
[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label *,
[data-testid="stSidebar"] [role="radiogroup"] p,
[data-testid="stSidebar"] [role="radiogroup"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Sidebar navigation spacing */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: transparent !important;
    border-radius: 8px;
    padding: 8px;
}

/* ============================================================
   MAIN HEADINGS AND TEXT
============================================================ */

h1, h2, h3 {
    color: #123B5D !important;
}

.stApp p {
    color: #334E68;
}

/* ============================================================
   CARDS AND CONTAINERS
============================================================ */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #D5E5ED;
    border-radius: 12px;
    padding: 12px;
}

/* ============================================================
   ALL BUTTONS
============================================================ */

/* Standard buttons, form submit buttons and social link buttons */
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

/* Force button text and nested elements to remain visible */
.stButton > button *,
.stFormSubmitButton > button *,
[data-testid="stFormSubmitButton"] button *,
[data-testid="stLinkButton"] a *,
.stLinkButton a * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Button hover */
.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stLinkButton"] a:hover,
.stLinkButton a:hover {
    background-color: #05616B !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border-color: #05616B !important;
}

/* Button focus */
.stButton > button:focus,
.stFormSubmitButton > button:focus,
[data-testid="stFormSubmitButton"] button:focus,
[data-testid="stLinkButton"] a:focus {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    outline: 2px solid #56B4C0 !important;
    outline-offset: 2px;
}

/* ============================================================
   INPUT FIELDS
============================================================ */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stDateInput input,
[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    border: 1px solid #9BB7C8 !important;
    border-radius: 6px;
}

/* Selectbox */
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

/* Selected dropdown text */
[data-baseweb="select"] input,
[data-baseweb="select"] span {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}

/* Dropdown options */
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #000000 !important;
}

/* Number input buttons */
.stNumberInput button {
    color: #000000 !important;
    background-color: #FFFFFF !important;
}

/* Input labels */
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stTextArea label {
    color: #123B5D !important;
}

/* ============================================================
   METRICS AND DATAFRAMES
============================================================ */

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #D5E5ED;
    padding: 15px;
    border-radius: 10px;
}

[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}

/* ============================================================
   DIVIDERS AND CAPTIONS
============================================================ */

hr {
    border-color: #B8D5E2;
}

.stCaption {
    color: #627D98;
}

/* ============================================================
   DEVELOPER AVATARS
============================================================ */

.developer-avatar {
    width: 65px;
    height: 65px;
    border-radius: 50%;
    background-color: #DCEBFA;
    color: #174A7E !important;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    font-weight: 700;
    border: 2px solid #B5D1ED;
    margin-bottom: 10px;
}

/* ============================================================
   DEVELOPER ROLE BADGES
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
    border: 1px solid #A8DFC0;
}

.member-role {
    background-color: #DCEBFA !important;
    color: #174A7E !important;
    border: 1px solid #B5D1ED;
}

/* ============================================================
   HOME PAGE TEXT VISIBILITY FIX
============================================================ */

/* All main page text */
[data-testid="stAppViewContainer"] .stMarkdown,
[data-testid="stAppViewContainer"] .stMarkdown p,
[data-testid="stAppViewContainer"] .stMarkdown li,
[data-testid="stAppViewContainer"] .stMarkdown strong,
[data-testid="stAppViewContainer"] .stMarkdown span {
    color: #334E68 !important;
}

/* Headings */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {
    color: #123B5D !important;
}

/* Subheaders and markdown bold text */
[data-testid="stAppViewContainer"] strong,
[data-testid="stAppViewContainer"] b {
    color: #123B5D !important;
}

/* Success message */
[data-testid="stAlert"] {
    color: #123B5D !important;
}

/* Alert text */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #123B5D !important;
}

/* Captions */
[data-testid="stAppViewContainer"] .stCaption,
[data-testid="stAppViewContainer"] small {
    color: #486581 !important;
}

/* Horizontal dividers */
[data-testid="stAppViewContainer"] hr {
    border-color: #B8D5E2 !important;
}

/* ============================================================
   VISIBILITY FIX: SIDEBAR HEADINGS
============================================================ */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}


/* ============================================================
   VISIBILITY FIX: HIGH / MEDIUM / LOW POTENTIAL BOXES
============================================================ */

/* All text inside success, warning and error boxes */
[data-testid="stAlert"] *,
[data-testid="stAlert"] h1,
[data-testid="stAlert"] h2,
[data-testid="stAlert"] h3,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}

/* Make category headings clearly visible */
[data-testid="stAlert"] h1,
[data-testid="stAlert"] h2,
[data-testid="stAlert"] h3 {
    font-weight: 700 !important;
}


/* ============================================================
   VISIBILITY FIX: GROUNDWATER NAVIGATION INFO BOX
============================================================ */

[data-testid="stAlert"] p,
[data-testid="stAlert"] div {
    color: #123B5D !important;
    -webkit-text-fill-color: #123B5D !important;
}
</style>
""", unsafe_allow_html=True)



# ============================================================
# 3. MODEL LOADING
# ============================================================

def find_model(obj, visited=None):

    if visited is None:
        visited = set()

    if id(obj) in visited:
        return None

    visited.add(id(obj))

    if (
        callable(getattr(obj, "predict", None))
        and callable(getattr(obj, "predict_proba", None))
        and hasattr(obj, "classes_")
    ):
        return obj

    if isinstance(obj, dict):

        preferred_keys = [
            "model",
            "classifier",
            "estimator",
            "lightgbm_model"
        ]

        for key in preferred_keys:

            if key in obj:

                result = find_model(
                    obj[key],
                    visited
                )

                if result is not None:
                    return result

        for value in obj.values():

            result = find_model(
                value,
                visited
            )

            if result is not None:
                return result

    elif isinstance(obj, (list, tuple)):

        for value in obj:

            result = find_model(
                value,
                visited
            )

            if result is not None:
                return result

    return None


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Model file could not be located."
        )

    saved_object = joblib.load(MODEL_PATH)

    model = find_model(saved_object)

    if model is None:

        raise ValueError(
            "Unable to load a compatible trained classifier."
        )

    return model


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

def haversine(
    lat1,
    lon1,
    lat2,
    lon2
):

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

    a = np.clip(
        a,
        0.0,
        1.0
    )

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

        features = list(
            model.booster_.feature_name()
        )

    elif hasattr(model, "feature_names_in_"):

        features = list(
            model.feature_names_in_
        )

    elif hasattr(model, "feature_name_"):

        features = list(
            model.feature_name_
        )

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

    lag_2 = (
        history[-2]
        if len(history) >= 2
        else np.nan
    )

    lag_3 = (
        history[-3]
        if len(history) >= 3
        else np.nan
    )

    previous_change = (
        lag_1 - lag_2
        if len(history) >= 2
        else np.nan
    )

    rolling_mean_3 = np.mean(
        history[-3:]
    )

    rolling_mean_6 = np.mean(
        history[-6:]
    )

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

    month_sin = np.sin(
        2 * np.pi * month / 12
    )

    month_cos = np.cos(
        2 * np.pi * month / 12
    )

    input_features = {

        "Latitude": latitude,

        "Longitude": longitude,

        "elevation_m": latest_record.get(
            "elevation_m",
            np.nan
        ),

        "slope_degrees": latest_record.get(
            "slope_degrees",
            np.nan
        ),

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

        "days_since_previous_measurement":
            days_since_previous,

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

    X = pd.DataFrame(
        [input_features]
    )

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

    booster = getattr(
        model,
        "booster_",
        None
    )

    pandas_categories = (
        getattr(
            booster,
            "pandas_categorical",
            None
        )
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

                X[column] = X[column].astype(
                    "category"
                )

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

    nearest_index = (
        station_locations["distance_km"].idxmin()
    )

    nearest_station = station_locations.loc[
        nearest_index
    ]

    station_code = nearest_station["Station Code"]

    distance_km = float(
        nearest_station["distance_km"]
    )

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

        for label, probability in zip(
            classes,
            probabilities
        )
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

        "selected_block": block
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

        st.success("### High Potential")

        st.write(
            "The model identifies the location "
            "as having high groundwater potential."
        )

    with col2:

        st.warning("### Medium Potential")

        st.write(
            "The model identifies the location "
            "as having medium groundwater potential."
        )

    with col3:

        st.error("### Low Potential")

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

    st.info(
        "Navigate to Groundwater Prediction to estimate "
        "groundwater potential for a selected location."
    )



def display_prediction_result(result):

    st.divider()

    st.subheader("Prediction Result")
    prediction = result["prediction"]

    color_map = {
        "High": "green",
        "Medium": "orange",
        "Low": "red"
    }

    prediction_color = color_map.get(prediction, "gray")

    with st.container(border=True):

        st.subheader("Prediction Result")

        st.badge(
            f"{prediction} Groundwater Potential",
            color=prediction_color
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

        "Class": list(
            result["probabilities"].keys()
        ),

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

    with st.container(border=True):

        st.badge(
            "Prediction Limitation",
            color="orange"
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
# 12. GROUNDWATER PREDICTION PAGE
# ============================================================

def prediction_page(model, df):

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

        st.session_state.pop(
            "prediction_result",
            None
        )

        with st.spinner(
            "Analyzing the selected location..."
        ):

            try:

                result = predict_groundwater(
                    model=model,
                    df=df,
                    latitude=latitude,
                    longitude=longitude,
                    district=district,
                    block=block
                )

                st.session_state[
                    "prediction_result"
                ] = result

            except Exception as error:

                st.error(
                    "Prediction could not be completed."
                )

                st.caption(
                    f"Technical details: {error}"
                )

    if "prediction_result" in st.session_state:

        display_prediction_result(
            st.session_state["prediction_result"]
        )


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

    # Developer information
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

    # Two developer cards per row
    for i in range(0, len(developers), 2):

        columns = st.columns(2)

        for column, developer in zip(
            columns,
            developers[i:i + 2]
        ):

            with column:

                with st.container(border=True):

                    # Generate initials automatically
                    initials = "".join(
                        word[0]
                        for word in developer["name"].split()[:2]
                    )

                    # Avatar and developer details
                    avatar_col, details_col = st.columns(
                        [1, 3]
                    )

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

                        st.subheader(
                            developer["name"]
                        )

                        st.caption(
                            f"USN: {developer['usn']}"
                        )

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

                    # Email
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

                            st.caption(
                                "GitHub not added"
                            )

                    with linkedin_col:

                        if developer["linkedin"]:

                            st.link_button(
                                "LinkedIn",
                                developer["linkedin"],
                                use_container_width=True
                            )

                        else:

                            st.caption(
                                "LinkedIn not added"
                            )

    # Project information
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

    # Developers page
    if page == "Developers":

        developers_page()

        return

    # Home page
    if page == "Home":

        home_page()

        return

    # Load resources for prediction
    try:

        model = load_model()

        df = load_dataset()

    except Exception as error:

        st.error(
            "Application initialization failed. "
            "Please check the model and application configuration."
        )

        st.caption(
            f"Technical details: {error}"
        )

        st.stop()

    # Prediction page
    if page == "Groundwater Prediction":

        prediction_page(
            model,
            df
        )


# ============================================================
# 15. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()