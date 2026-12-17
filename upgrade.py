"""Run once, next to app.py:  python upgrade.py   (original saved as app_backup.py)"""
from pathlib import Path

CSS = r'''# 2. CUSTOM DASHBOARD THEME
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
'''

HOME = r'''# 10. HOME PAGE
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
'''

PREDICT = r'''# 12. GROUNDWATER PREDICTION PAGE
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
'''

MAIN = r'''# 14. MAIN APPLICATION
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
'''


def swap(text, start, end, new):
    a, b = text.index(start), text.index(end)
    return text[:a] + new + text[b:]


def edit(text, old, new):
    assert text.count(old) == 1, f"Could not find: {old!r}"
    return text.replace(old, new)


source = Path("app.py").read_text(encoding="utf-8")
code = swap(source, "# 2. CUSTOM DASHBOARD THEME", "# 3. MODEL LOADING", CSS)
code = swap(code, "# 10. HOME PAGE", "# 11. PREDICTION RESULT DISPLAY", HOME)
code = swap(code, "# 12. GROUNDWATER PREDICTION PAGE", "# 13. DEVELOPERS PAGE", PREDICT)
code = swap(code, "# 14. MAIN APPLICATION", "# 15. APPLICATION ENTRY POINT", MAIN)

# Backend takes only latitude and longitude; district and block come from the nearest station
code = edit(code, "    longitude,\n    district,\n    block\n):\n\n    if not -90",
            "    longitude\n):\n\n    if not -90")
code = edit(code, "    prediction_date = pd.Timestamp.now().normalize()\n",
            "    prediction_date = pd.Timestamp.now().normalize()\n"
            '    district = station_data.iloc[-1]["District"]\n'
            '    block = station_data.iloc[-1]["Block"]\n')
code = edit(code, '    st.subheader("Prediction Result")\n    prediction =', "    prediction =")

compile(code, "app.py", "exec")
Path("app_backup.py").write_text(source, encoding="utf-8")
Path("app.py").write_text(code, encoding="utf-8")

config = Path(".streamlit/config.toml")
if not config.exists():
    config.parent.mkdir(exist_ok=True)
    config.write_text('[theme]\nbase="dark"\nprimaryColor="#087e8b"\n', encoding="utf-8")
print("app.py updated. Original saved as app_backup.py")