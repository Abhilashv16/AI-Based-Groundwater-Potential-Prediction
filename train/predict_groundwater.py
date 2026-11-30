
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

BACKEND_PATH = (
    PROJECT_ROOT / "train" / "predict_groundwater.py"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineering"
    / "groundwater_feature_engineered_2025.csv"
)

st.set_page_config(
    page_title="Groundwater AI Dashboard",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 15px;
        color: #9CA3AF;
        margin-bottom: 25px;
    }

    .result-card {
        padding: 22px;
        border-radius: 12px;
        background-color: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.25);
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df["Monitoring Date"] = pd.to_datetime(
        df["Monitoring Date"],
        errors="coerce"
    )

    return df


# ============================================================
# BACKEND EXECUTION
# ============================================================

def execute_prediction(
    latitude,
    longitude,
    district,
    block
):

    if not BACKEND_PATH.exists():
        raise FileNotFoundError(
            f"Backend script not found: {BACKEND_PATH}"
        )

    backend_input = (
        f"{latitude}\n"
        f"{longitude}\n"
        f"{district}\n"
        f"{block}\n"
    )

    process = subprocess.run(
        [
            sys.executable,
            str(BACKEND_PATH)
        ],
        input=backend_input,
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=120
    )

    if process.returncode != 0:

        error_message = (
            process.stderr.strip()
            or process.stdout.strip()
            or "Unknown backend error."
        )

        raise RuntimeError(error_message)

    return process.stdout


# ============================================================
# PARSE BACKEND OUTPUT
# ============================================================

def parse_prediction_output(output):

    result = {}

    patterns = {
        "prediction_date": (
            r"Prediction date:\s*(.+)"
        ),

        "station_code": (
            r"Nearest station:\s*(.+)"
        ),

        "distance": (
            r"Distance to nearest station:\s*([\d.]+)\s*km"
        ),

        "history_count": (
            r"Historical records used:\s*(\d+)"
        ),

        "latest_measurement": (
            r"Latest station measurement:\s*(.+)"
        ),

        "prediction": (
            r"Predicted class:\s*(.+)"
        )
    }

    for key, pattern in patterns.items():

        match = re.search(pattern, output)

        if match:
            result[key] = match.group(1).strip()

    probability_section = output.split(
        "Prediction probabilities:"
    )

    probabilities = {}

    if len(probability_section) > 1:

        for line in probability_section[1].splitlines():

            match = re.match(
                r"\s*([^:\n]+):\s*([\d.]+)\s*%",
                line
            )

            if match:

                class_name = match.group(1).strip()

                probability = float(match.group(2))

                probabilities[class_name] = probability

    result["probabilities"] = probabilities

    return result


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("Groundwater AI")

    st.caption(
        "AI-Based Groundwater Potential Prediction"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Groundwater Prediction",
            "Project Information"
        ]
    )

    st.divider()

    st.caption("Model: LightGBM")

    st.caption("Backend: Python")


# ============================================================
# LOAD DATASET
# ============================================================

try:

    df = load_dataset()

except Exception as error:

    st.error(str(error))
    st.stop()


# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        'Groundwater Potential Prediction'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning-Based Groundwater Assessment System'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # Dataset statistics

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Monitoring Stations",
            df["Station Code"].nunique()
        )

    with col2:

        st.metric(
            "Total Observations",
            len(df)
        )

    with col3:

        st.metric(
            "ML Algorithm",
            "LightGBM"
        )

    with col4:

        st.metric(
            "Dataset Year",
            "2025"
        )

    st.divider()

    st.subheader("Groundwater Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Monthly Monitoring Records**")

        monthly_data = (
            df.groupby(
                df["Monitoring Date"].dt.month
            )
            .size()
            .rename("Observations")
        )

        st.bar_chart(monthly_data)

    with col2:

        st.markdown("**Average Groundwater Level**")

        groundwater_trend = (
            df.groupby("Monitoring Date")[
                "Ground Water Level"
            ].mean()
        )

        st.line_chart(groundwater_trend)

    st.divider()

    st.subheader("Monitoring Dataset")

    st.dataframe(
        df[
            [
                "Station Code",
                "District",
                "Block",
                "Latitude",
                "Longitude",
                "Monitoring Date",
                "Ground Water Level"
            ]
        ].head(20),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Use the Groundwater Prediction page to predict "
        "groundwater potential for a geographical location."
    )


# ============================================================
# GROUNDWATER PREDICTION PAGE
# ============================================================

elif page == "Groundwater Prediction":

    st.title("Groundwater Potential Prediction")

    st.write(
        "Enter the location details to estimate groundwater potential."
    )

    st.divider()

    # Input form

    with st.form("groundwater_prediction_form"):

        st.subheader("Geographical Information")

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

        st.subheader("Administrative Information")

        district = st.text_input(
            "District",
            placeholder="Enter district name"
        )

        block = st.text_input(
            "Block",
            placeholder="Enter block name"
        )

        submitted = st.form_submit_button(
            "Predict Groundwater Potential",
            use_container_width=True
        )

    # Run backend

    if submitted:

        if not district.strip() or not block.strip():

            st.warning(
                "Please enter both District and Block."
            )

        else:

            try:

                with st.spinner(
                    "Running groundwater prediction model..."
                ):

                    output = execute_prediction(
                        latitude,
                        longitude,
                        district.strip(),
                        block.strip()
                    )

                    result = parse_prediction_output(output)

                if "prediction" not in result:

                    st.error(
                        "Could not extract prediction from backend output."
                    )

                    with st.expander("Backend output"):

                        st.code(output)

                else:

                    st.session_state["result"] = result

                    st.session_state["location"] = {
                        "latitude": latitude,
                        "longitude": longitude
                    }

            except subprocess.TimeoutExpired:

                st.error(
                    "Prediction timed out. Please try again."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # ========================================================
    # DISPLAY PREDICTION RESULT
    # ========================================================

    if "result" in st.session_state:

        result = st.session_state["result"]

        location = st.session_state["location"]

        st.divider()

        st.subheader("Prediction Result")

        prediction = result["prediction"]

        if prediction.lower() == "high":

            st.success(
                f"Predicted Groundwater Potential: {prediction}"
            )

        elif prediction.lower() == "medium":

            st.warning(
                f"Predicted Groundwater Potential: {prediction}"
            )

        elif prediction.lower() == "low":

            st.error(
                f"Predicted Groundwater Potential: {prediction}"
            )

        else:

            st.info(
                f"Predicted Groundwater Potential: {prediction}"
            )

        # Station information

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Nearest Station",
                result.get("station_code", "N/A")
            )

        with col2:

            distance = result.get("distance")

            st.metric(
                "Distance",
                f"{distance} km" if distance else "N/A"
            )

        with col3:

            st.metric(
                "Historical Records",
                result.get("history_count", "N/A")
            )

        # Probabilities

        st.divider()

        st.subheader("Prediction Probabilities")

        probabilities = result.get(
            "probabilities", {}
        )

        if probabilities:

            probability_df = pd.DataFrame({
                "Class": list(probabilities.keys()),
                "Probability (%)": list(probabilities.values())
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

        else:

            st.warning(
                "Prediction probabilities were not found "
                "in the backend output."
            )

        # Measurement information

        st.divider()

        st.subheader("Monitoring Station Information")

        col1, col2 = st.columns(2)

        with col1:

            st.write(
                "**Prediction Date:**",
                result.get("prediction_date", "N/A")
            )

            st.write(
                "**Latest Measurement:**",
                result.get("latest_measurement", "N/A")
            )

        with col2:

            st.write(
                "**Station Code:**",
                result.get("station_code", "N/A")
            )

            st.write(
                "**History Used:**",
                result.get("history_count", "N/A")
            )

        # Location map

        st.divider()

        st.subheader("Requested Location")

        map_df = pd.DataFrame({
            "latitude": [location["latitude"]],
            "longitude": [location["longitude"]]
        })

        st.map(
            map_df,
            latitude="latitude",
            longitude="longitude"
        )

        st.caption(
            "The map marks the requested prediction coordinates. "
            "It does not display the nearest monitoring station."
        )

        st.warning(
            "This is a nearest-station-assisted prediction. "
            "The backend uses historical groundwater measurements "
            "from the nearest monitoring station."
        )

        with st.expander("View complete backend output"):

            st.code(
                "Prediction backend output:\n\n"
                + str(result),
                language="text"
            )


# ============================================================
# PROJECT INFORMATION
# ============================================================

elif page == "Project Information":

    st.title("About the Project")

    st.markdown(
        """
        ## AI-Based Groundwater Potential Prediction

        The project aims to predict groundwater potential
        using machine learning and environmental information.

        ### Machine Learning Model

        - LightGBM Classifier

        ### Prediction Categories

        - High Potential
        - Medium Potential
        - Low Potential
        - Could Not Predict (if supported by the model)

        ### Data Sources and Features

        - Groundwater level observations
        - Geographical coordinates
        - Elevation
        - Slope
        - Rainfall (where available)
        - Historical groundwater measurements

        ### Prediction Workflow

        1. User enters geographical coordinates.
        2. Backend identifies the nearest monitoring station.
        3. Historical groundwater measurements are retrieved.
        4. Prediction features are constructed.
        5. The trained LightGBM model predicts the category.
        6. Class probabilities are returned to the dashboard.

        ### Technology Stack

        - Python
        - Streamlit
        - LightGBM
        - Pandas
        - NumPy
        - Joblib
        """
    )