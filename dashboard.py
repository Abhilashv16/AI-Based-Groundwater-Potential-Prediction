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
import base64, random, time
import folium
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

EARTH_URL = "https://upload.wikimedia.org/wikipedia/commons/9/97/The_Earth_seen_from_Apollo_17.jpg"
local_earth = BASE_DIR / "assets" / "earth.jpg"
if local_earth.exists():
    EARTH_URL = "data:image/jpeg;base64," + base64.b64encode(local_earth.read_bytes()).decode()

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
.stApp{background:linear-gradient(rgba(3,10,24,.68),rgba(3,10,24,.86)),url("EARTH") center/cover fixed #030a18;}
.stApp,.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp button{font-family:'Sora',sans-serif;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none;}
.block-container{max-width:1050px;padding-top:2rem;}
.nav{display:flex;flex-wrap:wrap;gap:28px;margin-bottom:28px;border-bottom:1px solid #ffffff33;}
.nav a{color:#cfe8ff!important;text-decoration:none!important;padding:10px 2px;border-bottom:3px solid transparent;}
.nav a:hover,.nav a.on{color:#fff!important;border-color:#4fd1e8;}
.hero{padding:48px 0 32px;}
.hero h1{font-size:clamp(2rem,5vw,3.6rem);line-height:1.15;max-width:16ch;}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin:16px 0 28px;}
.card{background:#0b1d36cc;border:1px solid #ffffff2e;border-top:4px solid var(--c,#4fd1e8);border-radius:12px;padding:18px;}
.cta{display:inline-block;background:#087e8b;color:#fff!important;text-decoration:none!important;padding:12px 22px;border-radius:8px;}
[data-testid="stMetric"],[class*="st-key-result_"],.st-key-prediction_limitation{background:#0b1d36cc;border-radius:12px;padding:16px;}
.st-key-result_high{border-left:6px solid #3ecf8e;}
.st-key-result_medium{border-left:6px solid #f2c14e;}
.st-key-result_low{border-left:6px solid #f07171;}
.result-pill,.limitation-pill,.developer-role{display:inline-block;padding:6px 14px;border-radius:8px;background:#174a7e;font-weight:700;margin-bottom:10px;}
.pill-high{background:#146b3a}.pill-medium{background:#8a5a00}.pill-low{background:#a12a2a}
.developer-avatar{width:60px;height:60px;border-radius:50%;background:#174a7e;display:flex;align-items:center;justify-content:center;font-weight:700;}
</style>""".replace("EARTH", EARTH_URL), unsafe_allow_html=True)


def nav(active):
    links = "".join(
        f'<a href="?page={key}" target="_self" class="{"on" if key == active else ""}">{text}</a>'
        for key, text in [("home", "Home"), ("predict", "Prediction"), ("team", "Developers")]
    )
    st.markdown(f'<div class="nav">{links}</div>', unsafe_allow_html=True)


def shatter():
    """Full-screen glass break. A unique name makes it replay on every click."""
    uid = f"s{time.time_ns()}"
    rim = [(0,0),(25,0),(55,0),(80,0),(100,0),(100,30),(100,65),(100,100),
           (72,100),(45,100),(20,100),(0,100),(0,70),(0,35)]
    mid = [(50 + (x-50)*random.uniform(.3,.55), 50 + (y-50)*random.uniform(.3,.55)) for x, y in rim]
    shards = []
    for i in range(len(rim)):
        j = (i + 1) % len(rim)
        shards += [[(50,50), mid[i], mid[j]], [mid[i], rim[i], rim[j], mid[j]]]
    css, divs = "", ""
    for n, pts in enumerate(shards):
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        poly = ",".join(f"{x:.1f}% {y:.1f}%" for x, y in pts)
        css += (f"@keyframes {uid}_{n}{{0%{{opacity:0;transform:none}}8%,30%{{opacity:1;transform:none}}"
                f"100%{{opacity:0;visibility:hidden;transform:translate({(cx-50)*1.6:.0f}vw,{(cy-50)+60:.0f}vh) "
                f"rotate({random.randint(-160,160)}deg) scale(.7)}}}}")
        divs += (f'<div class="{uid}" style="clip-path:polygon({poly});transform-origin:{cx:.0f}% {cy:.0f}%;'
                 f'animation:{uid}_{n} 1.5s ease-in forwards"></div>')
    css += (f".{uid}{{position:fixed;inset:0;z-index:999999;pointer-events:none;opacity:0;"
            "background:linear-gradient(125deg,#ffffff88,#9fdcff22 40%,#ffffff55 55%,#9fdcff33)}"
            f"@media(prefers-reduced-motion:reduce){{.{uid}{{display:none}}}}")
    st.markdown(f"<style>{css}</style>{divs}", unsafe_allow_html=True)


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
    longitude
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
    district = station_data.iloc[-1]["District"]
    block = station_data.iloc[-1]["Block"]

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
    st.markdown(
        '<div class="hero"><h1>Find groundwater potential anywhere on the map</h1>'
        '<p>A LightGBM model classifies a location as High, Medium or Low potential. '
        'Currently limited to 327 stations near the Bangalore region.</p>'
        '<a class="cta" href="?page=predict" target="_self">Choose a location</a></div>'
        '<h2>How it works</h2><div class="cards">'
        '<div class="card"><h3>Pick a point</h3><p>Click the map, use your current location or type coordinates.</p></div>'
        '<div class="card"><h3>Match a station</h3><p>The nearest reference station supplies the model inputs.</p></div>'
        '<div class="card"><h3>Read the result</h3><p>See the class, probabilities and SHAP explanation.</p></div></div>'
        '<h2>Prediction categories</h2><div class="cards">'
        '<div class="card" style="--c:#3ecf8e"><h3>High</h3><p>High groundwater potential.</p></div>'
        '<div class="card" style="--c:#f2c14e"><h3>Medium</h3><p>Medium groundwater potential.</p></div>'
        '<div class="card" style="--c:#f07171"><h3>Low</h3><p>Low groundwater potential.</p></div></div>',
        unsafe_allow_html=True
    )


# ============================================================
# 11. PREDICTION RESULT DISPLAY
# ============================================================

def display_prediction_result(result):

    st.divider()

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
def set_point(lat, lon):
    st.session_state["lat"] = float(lat)
    st.session_state["lon"] = float((lon + 180) % 360 - 180)


def prediction_page(model, df, shap_explainer=None, background_data=None, shap_error=None):
    state = st.session_state
    state.setdefault("lat", 13.0)
    state.setdefault("lon", 77.5)
    st.title("Choose a location")

    if st.toggle("Use my current location"):
        location = get_geolocation()
        if location and "coords" in location:
            here = (location["coords"]["latitude"], location["coords"]["longitude"])
            if state.get("seen_gps") != here:
                state["seen_gps"] = here
                set_point(*here)
        elif location:
            st.warning("Location unavailable. Allow access in your browser or click the map.")
    else:
        state.pop("seen_gps", None)

    st.caption("Click anywhere on the map to move the pin.")
    point = (state["lat"], state["lon"])
    pin = folium.FeatureGroup()
    folium.Marker(point).add_to(pin)
    clicked = st_folium(
        folium.Map(location=[13.0, 77.5], zoom_start=9),
        feature_group_to_add=pin, center=point, height=420,
        use_container_width=True, returned_objects=["last_clicked"], key="picker"
    )
    click = (clicked or {}).get("last_clicked")
    if click and click != state.get("seen_click"):
        state["seen_click"] = click
        set_point(click["lat"], click["lng"])
        st.rerun()

    col1, col2 = st.columns(2)
    col1.number_input("Latitude", -90.0, 90.0, format="%.6f", key="lat")
    col2.number_input("Longitude", -180.0, 180.0, format="%.6f", key="lon")

    old = state.get("prediction_result")
    if old and (old["target_latitude"], old["target_longitude"]) != (state["lat"], state["lon"]):
        state.pop("prediction_result")

    if st.button("Predict groundwater potential", type="primary", use_container_width=True):
        shatter()
        state.pop("prediction_result", None)
        try:
            state["prediction_result"] = predict_groundwater(
                model, df, state["lat"], state["lon"]
            )
        except Exception as error:
            st.error("Prediction could not be completed.")
            st.caption(f"Technical details: {error}")

    if "prediction_result" in state:
        result = state["prediction_result"]
        display_prediction_result(result)
        display_shap_explanation(result, shap_explainer, background_data, shap_error)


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
    page = st.query_params.get("page", "home")
    nav(page if page in ("predict", "team") else "home")

    if page == "team":
        developers_page()
    elif page == "predict":
        try:
            model, shap_explainer, background_data, shap_error = load_model()
            df = load_dataset()
        except Exception as error:
            st.error("Application initialization failed. Check the model and data files.")
            st.caption(f"Technical details: {error}")
            st.stop()
        prediction_page(model, df, shap_explainer, background_data, shap_error)
    else:
        home_page()


# ============================================================
# 15. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()