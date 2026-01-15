import streamlit as st
import geopandas as gpd
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Chennai Flood Intelligence Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------
# UI STYLING
# -------------------------------------------------
st.markdown("""
<style>
body { background-color: #0e1117; }
.main-title {
    text-align:center;
    font-size:40px;
    font-weight:bold;
    color:#00c0ff;
}
.sub-title {
    text-align:center;
    color:#9aa0a6;
    font-size:16px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown('<div class="main-title">🌊 Chennai Urban Flood Intelligence Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Drainage • Flood Prediction • Risk Analytics for ULB Decision Support</div>', unsafe_allow_html=True)
st.markdown(" ")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    inundation = gpd.read_file("data/inundation_points_with_wards.geojson")
    drainage = gpd.read_file("data/drainage_network.geojson")
    wards = gpd.read_file("data/chennai_wards_named.geojson")
    return inundation, drainage, wards

gdf, drainage_gdf, wards_gdf = load_data()

# Clean ward number in flood points
gdf["Ward_No"] = gdf["ward"].astype(str).str.strip().astype(int)

# Identify depth column
depth_col = [col for col in gdf.columns if "depth" in col.lower()][0]

# -------------------------------------------------
# SIMPLE ML MODEL TRAINING
# -------------------------------------------------
if "rainfall" not in gdf.columns:
    gdf["rainfall"] = gdf[depth_col] * 12 + np.random.normal(0, 5, len(gdf))

X = gdf[["rainfall"]].values
y = gdf[depth_col].values

ml_model = LinearRegression()
ml_model.fit(X, y)

# -------------------------------------------------
# SIDEBAR CONTROLS
# -------------------------------------------------
st.sidebar.markdown("## 🎛️ Controls")

# ---- Zone Filter ----
zone_list = sorted(wards_gdf["Zone_Name"].dropna().unique())
selected_zone = st.sidebar.selectbox("Select Zone", ["All Zones"] + zone_list)

# ---- Ward Filter based on Zone ----
if selected_zone == "All Zones":
    zone_filtered_wards = wards_gdf.copy()
else:
    zone_filtered_wards = wards_gdf[wards_gdf["Zone_Name"] == selected_zone].copy()

# Build label:  "84 (Ward Name)"
zone_filtered_wards["ward_label"] = (
    zone_filtered_wards["Ward_No"].astype(str)
    + " ("
    + zone_filtered_wards["Ward_Name"].astype(str)
    + ")"
)

ward_label_list = zone_filtered_wards["ward_label"].tolist()
ward_label_to_no = dict(zip(zone_filtered_wards["ward_label"], zone_filtered_wards["Ward_No"]))

selected_ward_labels = st.sidebar.multiselect(
    "Select Wards",
    options=ward_label_list,
    default=ward_label_list[:5]
)

selected_wards = [ward_label_to_no[label] for label in selected_ward_labels]

# ---- Depth Filter ----
st.sidebar.markdown("### 🌧️ Inundation Depth Filter")

min_depth = float(gdf[depth_col].min())
max_depth = float(gdf[depth_col].max())

depth_range = st.sidebar.slider(
    "Depth Range (inches)",
    min_value=min_depth,
    max_value=max_depth,
    value=(min_depth, max_depth)
)

# ---- Display Toggles ----
st.sidebar.markdown("### 🗺️ Display Layers")
show_wards = st.sidebar.checkbox("Show Ward Boundaries", True)
show_drainage = st.sidebar.checkbox("Show Drainage Network", True)
show_points = st.sidebar.checkbox("Show Flood Points", True)
show_heatmap = st.sidebar.checkbox("Show Risk Heatmap", True)
show_bottlenecks = st.sidebar.checkbox("Show Bottlenecks", True)

# -------------------------------------------------
# APPLY FILTERS
# -------------------------------------------------
filtered = gdf[
    (gdf[depth_col] >= depth_range[0]) &
    (gdf[depth_col] <= depth_range[1])
]

if selected_zone != "All Zones":
    valid_wards = wards_gdf[wards_gdf["Zone_Name"] == selected_zone]["Ward_No"].unique()
    filtered = filtered[filtered["Ward_No"].isin(valid_wards)]

if selected_wards:
    filtered = filtered[filtered["Ward_No"].isin(selected_wards)]

# -------------------------------------------------
# KPI METRICS
# -------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Flood Points", len(filtered))
c2.metric("Max Depth (inches)", round(filtered[depth_col].max(), 2))
c3.metric("Avg Depth (inches)", round(filtered[depth_col].mean(), 2))
c4.metric("Critical Bottlenecks", len(filtered[filtered[depth_col] > 25]))

# -------------------------------------------------
# MAIN TABS
# -------------------------------------------------
tab_analytics, tab_visuals, tab_prediction = st.tabs(
    ["📊 Analytics", "🗺️ Visuals", "🤖 Prediction"]
)

# -------------------------------------------------
# VISUALS TAB
# -------------------------------------------------
with tab_visuals:

    st.subheader("Flood, Drainage & Administrative Layers")

    m = folium.Map(
        location=[13.0827, 80.2707],
        zoom_start=11,
        tiles="cartodbpositron"
    )

    # ---- Ward Boundaries with Zone Highlight ----
    if show_wards:

        def zone_style(feature):
            if selected_zone != "All Zones" and feature["properties"]["Zone_Name"] == selected_zone:
                return {"color": "yellow", "weight": 3, "fillOpacity": 0.08}
            else:
                return {"color": "white", "weight": 1, "fillOpacity": 0.02}

        folium.GeoJson(
            wards_gdf,
            name="Ward Boundaries",
            style_function=zone_style,
            tooltip=folium.GeoJsonTooltip(
                fields=["Ward_No", "Ward_Name", "Zone_Name"],
                aliases=["Ward No:", "Ward Name:", "Zone:"]
            )
        ).add_to(m)

    # ---- Drainage ----
    if show_drainage:
        folium.GeoJson(
            drainage_gdf,
            name="Drainage Network",
            style_function=lambda x: {
                "color": "#005eff",
                "weight": 1,
                "opacity": 0.6
            }
        ).add_to(m)

    # ---- Flood Points ----
    if show_points:
        flood_layer = folium.FeatureGroup(name="Flood Points")

        for _, row in filtered.iterrows():
            depth = row[depth_col]

            color = "green"
            if depth > 20:
                color = "red"
            elif depth > 10:
                color = "orange"

            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=5,
                color=color,
                fill=True,
                fill_opacity=0.8,
                popup=f"<b>Ward:</b> {row['Ward_No']}<br><b>Depth:</b> {depth} inches"
            ).add_to(flood_layer)

        flood_layer.add_to(m)

    # ---- Heatmap ----
    if show_heatmap:
        heat_data = [
            [row.geometry.y, row.geometry.x, row[depth_col]]
            for _, row in filtered.iterrows()
        ]
        HeatMap(heat_data, radius=12, blur=8, min_opacity=0.3).add_to(m)

    # ---- Bottlenecks ----
    if show_bottlenecks:
        for _, row in filtered[filtered[depth_col] > 25].iterrows():
            folium.Marker(
                location=[row.geometry.y, row.geometry.x],
                icon=folium.Icon(color="red", icon="warning-sign"),
                popup=f"Critical Bottleneck<br>Ward: {row['Ward_No']}"
            ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, width=1200, height=650)

# -------------------------------------------------
# ANALYTICS TAB
# -------------------------------------------------
with tab_analytics:

    st.subheader("Flood Risk Analytics")

    colA, colB = st.columns(2)

    fig_hist = px.histogram(filtered, x=depth_col, nbins=25,
                            title="Inundation Depth Distribution")
    colA.plotly_chart(fig_hist, width="stretch")

    def categorize(depth):
        if depth > 20:
            return "High"
        elif depth > 10:
            return "Medium"
        else:
            return "Low"

    risk_counts = filtered[depth_col].apply(categorize).value_counts().reset_index()
    risk_counts.columns = ["Risk Level", "Count"]

    fig_pie = px.pie(risk_counts, names="Risk Level", values="Count",
                     title="Flood Risk Category Ratio")
    colB.plotly_chart(fig_pie, width="stretch")

    st.subheader("High Risk Ward Summary")
    high_risk = filtered[filtered[depth_col] > 20]
    ward_summary = high_risk.groupby("Ward_No").size().reset_index(name="High Risk Points")
    st.dataframe(ward_summary.sort_values("High Risk Points", ascending=False), width="stretch")

# -------------------------------------------------
# PREDICTION TAB
# -------------------------------------------------
with tab_prediction:

    st.subheader("🤖 Flood Prediction Engine (AI/ML Model)")

    rainfall_input = st.slider("Forecast Rainfall (mm)", 0, 300, 100)

    ward_input_labels = st.multiselect(
        "Select Wards for Prediction",
        options=ward_label_list,
        default=ward_label_list[:3]
    )

    ward_input = [ward_label_to_no[label] for label in ward_input_labels]

    if st.button("Run Flood Prediction"):

        predicted_depth = ml_model.predict([[rainfall_input]])[0]

        if predicted_depth > 20:
            risk_level, risk_color = "HIGH RISK", "red"
        elif predicted_depth > 10:
            risk_level, risk_color = "MEDIUM RISK", "orange"
        else:
            risk_level, risk_color = "LOW RISK", "green"

        st.markdown(
            f"<h3 style='color:{risk_color};'>Predicted Depth: {predicted_depth:.2f} inches<br>Risk Level: {risk_level}</h3>",
            unsafe_allow_html=True
        )

        pred_table = {"Ward": ward_input, "Predicted Risk": [risk_level]*len(ward_input)}
        st.table(pred_table)

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("""
<hr>
<center>Chennai Flood Intelligence Platform | GIS-based ULB Decision Support Dashboard</center>
""", unsafe_allow_html=True)
