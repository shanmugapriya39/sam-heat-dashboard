"""
SAM-Heat Streamlit app - step 2: the dashboard
Run:  streamlit run app.py
"""
import base64
import json
from pathlib import Path

import folium
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
import streamlit as st
from matplotlib import colormaps
from rasterio.transform import rowcol
from streamlit_folium import st_folium

st.set_page_config(page_title="SAM-Heat | Dubai urban heat", layout="wide")
DATA = Path(__file__).resolve().parent / "app_data"
if not DATA.exists():                      # data files uploaded next to app.py instead
    DATA = Path(__file__).resolve().parent

CLASSES = ["Water", "Vegetation", "Sand", "Bright built-up", "Dark built-up"]
CLASS_COLORS = ["#3b7dd8", "#4a9b5a", "#d9a441", "#b8b8b8", "#5b4b44"]
CHANGE = {1: ("Persistent", "#f08c00"), 2: ("Emerging", "#e03131"), 3: ("Disappearing", "#1971c2")}
YEARS = ["2019", "2025"]

# Physics-only model results from physics_test.py (5 km spatial-block cross-validation)
PHYSICS_R2 = {
    "Day: held-out districts": 0.66,
    "Day: radiance mixing": 0.66,
    "Day: 270 m to 90 m": 0.66,
    "Day: 2019 fit applied to 2025": 0.66,
    "Night: 2025": 0.40,
    "Night: 2019": 0.20,
}
DAY_RMSE_C = 1.7


# ---------------- data ----------------
@st.cache_data
def load(name):
    """Return (array with NaN for no data, folium bounds, affine transform)."""
    with rasterio.open(DATA / name) as src:
        a = src.read(1).astype("float32")
        nd = src.nodata
        if nd is not None and not np.isnan(nd):
            a[a == nd] = np.nan
        b, tr = src.bounds, src.transform
    return a, [[b.bottom, b.left], [b.top, b.right]], tr


def exists(name):
    return (DATA / name).exists()


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def rgba_continuous(a, vmin, vmax, cmap):
    norm = np.clip((a - vmin) / (vmax - vmin), 0, 1)
    rgba = (colormaps[cmap](np.nan_to_num(norm)) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(np.isfinite(a), 255, 0)
    return rgba


def rgba_categorical(a, colors):
    rgba = np.zeros(a.shape + (4,), np.uint8)
    for v, hexc in colors.items():
        rgba[a == v] = (*hex_rgb(hexc), 255)
    return rgba


def class_means(vals, cls):
    out = []
    for i in range(len(CLASSES)):
        m = (cls == i) & np.isfinite(vals)
        out.append(float(np.nanmean(vals[m])) if m.any() else np.nan)
    return out


def swatches(items):
    html = "".join(
        f"<span style='display:inline-block;width:12px;height:12px;background:{c};"
        f"border-radius:2px;margin:0 6px 0 12px;vertical-align:middle'></span>{n}"
        for n, c in items)
    st.markdown(html, unsafe_allow_html=True)


# ---------------- sidebar ----------------
st.sidebar.title("SAM-Heat")
st.sidebar.caption("Urban heat hotspots in Dubai from satellite data, 2019 vs 2025")
SCALE_LAYERS = {
    "Scale: coarse ~800 m": ("scale_coarse.tif", "Day 2025 temperature averaged to about 800 m (the coarse input)"),
    "Scale: sharpened 90 m": ("scale_sharp_90.tif", "Day 2025, ~800 m sharpened to 90 m from surface types"),
    "Scale: real 90 m": ("scale_truth_90.tif", "Day 2025, real Landsat temperature at 90 m (to compare)"),
}
layer = st.sidebar.radio("Map layer", ["Surface temperature", "Temperature change 2019→2025",
                                       "Hotspot change 2019→2025", "Surface type"] + list(SCALE_LAYERS)
                         + ["Scale: aggregation error"])
tod = st.sidebar.radio("Time of day", ["Day", "Night"], horizontal=True).lower()
year = st.sidebar.radio("Year", YEARS, index=1, horizontal=True)
opacity = st.sidebar.slider("Layer opacity", 0.0, 1.0, 0.7, 0.05)
st.sidebar.markdown("---")
st.sidebar.caption("Day: Landsat 8/9 (about 10:30). Night: ECOSTRESS. "
                   "Surface types: Sentinel-2 rules. Hotspots: Getis-Ord Gi*. "
                   "Click the map to read values at a point.")

# ---------------- header ----------------
st.title("SAM-Heat: where Dubai's surfaces heat up, and why")

day = {y: load(f"day_{y}.tif")[0] for y in YEARS}
night = {y: load(f"night_{y}.tif")[0] for y in YEARS}
cls = {y: load(f"class_{y}.tif")[0] for y in YEARS}
temps = day if tod == "day" else night
_, BOUNDS, TR = load("day_2025.tif")

area = st.sidebar.radio("Figures and charts cover", ["Area shown on the map", "Whole study area"])
summary_box = st.container()      # filled in after the map, once we know which area is shown
metric_box = st.container()
ch_name = f"change_{tod}.tif"

# ---------------- thermal mixture helpers ----------------
SCALE = json.loads((DATA / "scale_results.json").read_text()) if exists("scale_results.json") else None
LAM, C1, C2 = 10.9e-6, 1.191042e-16, 1.4387752e-2


def planck(t_c):
    return C1 / (LAM ** 5 * (np.exp(C2 / (LAM * (np.asarray(t_c) + 273.15))) - 1))


def planck_inv(rad):
    return C2 / (LAM * np.log(1 + C1 / (LAM ** 5 * rad))) - 273.15


def mix_panel(r, c, k=3):
    """Show what is inside the ~90 m satellite pixel around (r, c) and the temperature that mix predicts."""
    r0, c0 = r // k * k, c // k * k
    block = cls["2025"][r0:r0 + k, c0:c0 + k]
    block = block[np.isfinite(block)].astype(int)
    if block.size == 0:
        return
    f = np.bincount(block, minlength=5) / block.size
    a = np.array([np.nan if x is None else x for x in SCALE["class_temps_c"]], dtype=float)
    e = np.array(SCALE["emissivity"])
    f = np.where(np.isfinite(a), f, 0)
    if f.sum() == 0:
        return
    a = np.nan_to_num(a)
    pred = float(planck_inv((f * e * planck(a)).sum() / (f * e).sum()))
    obs = load("scale_truth_90.tif")[0][r, c] if exists("scale_truth_90.tif") else np.nan
    st.markdown("**Thermal mixture** (the 90 m satellite pixel here, day 2025)")
    fig = go.Figure()
    for i in np.argsort(-f):
        if f[i] > 0:
            fig.add_trace(go.Bar(x=[f[i] * 100], y=[""], orientation="h", name=CLASSES[i],
                                 marker_color=CLASS_COLORS[i],
                                 hovertemplate=f"{CLASSES[i]}: {f[i] * 100:.0f}%<extra></extra>"))
    fig.update_layout(barmode="stack", height=110, margin=dict(l=0, r=0, t=0, b=0), showlegend=True,
                      legend=dict(orientation="h", y=-0.4, font=dict(size=10)), xaxis=dict(range=[0, 100], visible=False))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.write(f"Mix predicts **{pred:.1f} °C**" + (f" · satellite measured **{obs:.1f} °C**" if np.isfinite(obs) else ""))


# ---------------- map ----------------
STEP = 2  # draw every 2nd pixel to keep the map fast
if layer == "Surface temperature":
    both = np.concatenate([temps[y][np.isfinite(temps[y])] for y in YEARS])
    vmin, vmax = np.percentile(both, [2, 98])
    img = rgba_continuous(temps[year][::STEP, ::STEP], vmin, vmax, "inferno")
    legend = f"{tod.capitalize()} surface temperature, {year}: {vmin:.0f} °C (dark) to {vmax:.0f} °C (bright)"
elif layer == "Temperature change 2019→2025":
    d = temps["2025"] - temps["2019"]
    lim = np.nanpercentile(np.abs(d), 98)
    img = rgba_continuous(d[::STEP, ::STEP], -lim, lim, "RdBu_r")
    legend = f"{tod.capitalize()} temperature change: −{lim:.1f} °C (blue) to +{lim:.1f} °C (red)"
elif layer == "Hotspot change 2019→2025":
    if not exists(ch_name):
        st.warning(f"No {tod} hotspot change file found. Run hotspots_gistar.py, then prepare_data.py.")
        st.stop()
    img = rgba_categorical(load(ch_name)[0][::STEP, ::STEP], {k: v[1] for k, v in CHANGE.items()})
    legend = None
    swatches([v for v in CHANGE.values()])
elif layer in SCALE_LAYERS:
    if not exists(SCALE_LAYERS[layer][0]):
        st.warning("Run the new prepare_data.py to add the scale layers.")
        st.stop()
    a = load(SCALE_LAYERS[layer][0])[0]
    vmin, vmax = np.nanpercentile(day["2025"], [2, 98])     # same colours for all three, to compare
    img = rgba_continuous(a[::STEP, ::STEP], vmin, vmax, "inferno")
    legend = f"{SCALE_LAYERS[layer][1]}: {vmin:.0f} °C (dark) to {vmax:.0f} °C (bright)"
elif layer == "Scale: aggregation error":
    if not exists("scale_aggdiff_270.tif"):
        st.warning("Run the new prepare_data.py to add the scale layers.")
        st.stop()
    a = load("scale_aggdiff_270.tif")[0]
    lim = max(float(np.nanpercentile(np.abs(a), 99)), 0.05)
    img = rgba_continuous(a[::STEP, ::STEP], -lim, lim, "RdBu_r")
    legend = (f"Day 2025 at 270 m: averaging heat radiation minus averaging temperatures, "
              f"−{lim:.2f} °C (blue) to +{lim:.2f} °C (red). Largest where hot and cool surfaces mix.")
else:
    img = rgba_categorical(cls[year][::STEP, ::STEP], dict(enumerate(CLASS_COLORS)))
    legend = None
    swatches(list(zip(CLASSES, CLASS_COLORS)))
if legend:
    st.caption(legend)

left, right = st.columns([3, 1])
with left:
    m = folium.Map(location=[25.15, 55.30], zoom_start=11, tiles=None, control_scale=True)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite photo").add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Street Map", name="Street map (English)").add_to(m)
    folium.raster_layers.ImageOverlay(image=img, bounds=BOUNDS, opacity=opacity,
                                      mercator_project=True, name=layer).add_to(m)
    if exists("wayback_bounds.json"):
        wb = json.loads((DATA / "wayback_bounds.json").read_text())
        folium.Rectangle(bounds=[[wb["south"], wb["west"]], [wb["north"], wb["east"]]],
                         color="#00e5ff", weight=3, fill=False,
                         tooltip="0.5 m photo test area (Dubai Hills): see the slider below").add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Place names (English)", overlay=True, control=True).add_to(m)
    folium.LayerControl().add_to(m)
    out = st_folium(m, height=560, returned_objects=["last_clicked", "bounds"], key="map")

with right:
    st.subheader("At this point")
    click = (out or {}).get("last_clicked")
    if not click:
        st.write("Click anywhere on the map.")
    else:
        r, c = rowcol(TR, click["lng"], click["lat"])
        if 0 <= r < day["2025"].shape[0] and 0 <= c < day["2025"].shape[1]:
            st.caption(f"{click['lat']:.4f} N, {click['lng']:.4f} E")
            for y in YEARS:
                k = cls[y][r, c]
                st.write(f"**{y}**: {CLASSES[int(k)] if np.isfinite(k) else 'no data'}")
                st.write(f"Day {day[y][r, c]:.1f} °C · Night {night[y][r, c]:.1f} °C")
            if exists(ch_name):
                v = load(ch_name)[0][r, c]
                st.write(f"{tod.capitalize()} hotspot: **{CHANGE[int(v)][0] if v in CHANGE else 'none'}**")
            if SCALE:
                mix_panel(r, c)
        else:
            st.write("Outside the study area.")

# ---------------- charts ----------------
# ---------------- area the figures cover ----------------
WIN, area_label = (slice(None), slice(None)), "whole study area"
bnds = (out or {}).get("bounds") or {}
sw, ne = bnds.get("_southWest") or {}, bnds.get("_northEast") or {}
if area.startswith("Area") and sw.get("lat") is not None and ne.get("lat") is not None:
    ra, ca = rowcol(TR, sw["lng"], ne["lat"])     # top-left
    rb, cb = rowcol(TR, ne["lng"], sw["lat"])     # bottom-right
    hh, ww = day["2025"].shape
    ra, rb = max(0, min(ra, rb)), min(hh, max(ra, rb) + 1)
    ca, cb = max(0, min(ca, cb)), min(ww, max(ca, cb) + 1)
    if rb - ra > 5 and cb - ca > 5:
        WIN = (slice(ra, rb), slice(ca, cb))
        km2 = (rb - ra) * (cb - ca) * abs(TR.a) * 111.32 * np.cos(np.radians(25.15)) * abs(TR.e) * 110.57
        area_label = f"area shown on the map (about {km2:,.0f} km²)"

dm = class_means(day[year][WIN], cls[year][WIN])
nm = class_means(night[year][WIN], cls[year][WIN])
with summary_box:
    if np.all(np.isnan(dm)) or np.all(np.isnan(nm)):
        st.markdown(f"No land data in the {area_label}. Zoom out or move the map.")
    else:
        hot, warm = int(np.nanargmax(dm)), int(np.nanargmax(nm))
        st.markdown(
            f"In the **{area_label}**, {year}: **{CLASSES[hot].lower()}** was the hottest surface by day "
            f"(**{dm[hot]:.1f} °C**), but **{CLASSES[warm].lower()}** stayed warmest at night "
            f"(**{nm[warm]:.1f} °C**). Surface types differed by **{np.nanmax(dm) - np.nanmin(dm):.1f} °C** "
            f"by day and only **{np.nanmax(nm) - np.nanmin(nm):.1f} °C** at night.")
with metric_box:
    c1, c2, c3, c4 = st.columns(4)
    t_now, t_then = temps[year][WIN], temps["2019"][WIN]
    if np.isfinite(t_now).any():
        c1.metric(f"Mean {tod} temperature, {year}", f"{np.nanmean(t_now):.1f} °C",
                  f"{np.nanmean(temps['2025'][WIN]) - np.nanmean(t_then):+.1f} °C vs 2019" if year == "2025" else None,
                  delta_color="inverse")
    if exists(ch_name):
        ch = load(ch_name)[0][WIN]
        land = np.isfinite(ch)
        if land.any():
            share = {v: 100 * np.sum(ch[land] == v) / land.sum() for v in CHANGE}
            c2.metric(f"Persistent {tod} hotspots", f"{share[1]:.1f}% of land")
            c3.metric(f"Emerging {tod} hotspots", f"{share[2]:.1f}% of land")
            c4.metric(f"Disappearing {tod} hotspots", f"{share[3]:.1f}% of land")
    st.caption(f"Figures and charts below cover the {area_label}. Change this in the sidebar.")

st.markdown("---")
a, b = st.columns(2)

with a:
    st.subheader(f"Day vs night by surface type, {year}")
    st.caption(f"Covers the {area_label}.")
    order = np.argsort(dm)
    fig = go.Figure()
    for i in order:
        fig.add_trace(go.Scatter(x=[nm[i], dm[i]], y=[CLASSES[i]] * 2, mode="lines",
                                 line=dict(color="#ccc", width=3), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[nm[i] for i in order], y=[CLASSES[i] for i in order], mode="markers",
                             name="Night", marker=dict(size=13, color="#3b5bdb"),
                             hovertemplate="%{y}: %{x:.1f} °C<extra>Night</extra>"))
    fig.add_trace(go.Scatter(x=[dm[i] for i in order], y=[CLASSES[i] for i in order], mode="markers",
                             name="Day", marker=dict(size=13, color="#e8590c"),
                             hovertemplate="%{y}: %{x:.1f} °C<extra>Day</extra>"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="°C",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

with b:
    st.subheader(f"What changed the {tod} temperature? Land-cover transitions")
    c19, c25, d = cls["2019"][WIN], cls["2025"][WIN], (temps["2025"] - temps["2019"])[WIN]
    ok = np.isfinite(c19) & np.isfinite(c25) & np.isfinite(d)
    same = ok & (c19 == c25)
    baseline = float(np.nanmean(d[same]))   # weather difference between years
    df = pd.DataFrame({"from": c19[ok].astype(int), "to": c25[ok].astype(int), "dT": d[ok]})
    g = df[df["from"] != df["to"]].groupby(["from", "to"])["dT"].agg(["size", "mean"]).reset_index()
    lat = (BOUNDS[0][0] + BOUNDS[1][0]) / 2
    px_km2 = abs(TR.a) * 111.32 * np.cos(np.radians(lat)) * abs(TR.e) * 110.57
    g["Area (km²)"] = (g["size"] * px_km2).round(2)
    g["Extra warming (°C)"] = (g["mean"] - baseline).round(2)
    g["Change"] = [f"{CLASSES[f]} → {CLASSES[t]}" for f, t in zip(g["from"], g["to"])]
    g = g.sort_values("Area (km²)", ascending=False).head(8)
    st.caption(f"Extra warming = change beyond the {baseline:+.2f} °C seen on unchanged surfaces "
               f"(which reflects different weather between the two periods).")
    st.dataframe(g[["Change", "Area (km²)", "Extra warming (°C)"]], hide_index=True,
                 width="stretch")

st.markdown("---")
p, q = st.columns(2)

with p:
    st.subheader("Does the physics work? Tests of the physics-only model")
    tests = list(PHYSICS_R2)
    fig = go.Figure(go.Bar(
        x=[PHYSICS_R2[t] for t in tests], y=tests, orientation="h",
        marker_color=["#e8590c" if t.startswith("Day") else "#adb5bd" for t in tests],
        text=[f"{PHYSICS_R2[t]:.2f}" for t in tests], textposition="outside",
        hovertemplate="%{y}<br>R² %{x:.2f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1], title="R² (share of temperature variation explained)")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"By day, five surface types and their physics explain 66% of the temperature pattern in "
               f"districts the model never saw (typical error {DAY_RMSE_C} °C), and the result holds across "
               f"scales and years. Night is weaker because there are few night passes; a rerun with more is planned.")

with q:
    st.subheader("How each surface heats and cools through the day")
    if exists("daily_cycle.csv"):
        dc = pd.read_csv(DATA / "daily_cycle.csv", dtype={"period": str})
        periods = [y for y in YEARS if (dc["period"] == y).any()]
        per = st.radio("Period", periods, horizontal=True, key="cycle_period",
                       format_func=lambda y: "2018–2020" if y == "2019" else "2023–2025")
        d = dc[dc["period"] == per].sort_values("order")
        fig = go.Figure()
        for c, col in zip(CLASSES, CLASS_COLORS):
            s = d[d["surface"] == c]
            if len(s):
                fig.add_trace(go.Scatter(x=s["slot"], y=s["temp_c"], mode="lines+markers", name=c,
                                         line=dict(color=col, width=2.5),
                                         hovertemplate=c + "<br>%{x}: %{y:.1f} °C<extra></extra>"))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="°C",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        st.caption("ECOSTRESS passes at different times of day. Time windows with no usable passes are left out.")
    else:
        st.info("Run prepare_data.py to add the daily cycle.")

st.markdown("---")
st.subheader("Thermal mixture, aggregation and sharpening")
if SCALE:
    cm, fm = SCALE.get("coarse_m", 810), SCALE.get("fine_m", 90)
    st.markdown(
        "A satellite thermal pixel is a **mixture** of the surfaces inside it. Going from fine to coarse "
        "(**aggregation**) must average heat *radiation*, not temperatures. Going from coarse to fine "
        "(**disaggregation** or sharpening) uses what is on the ground to split each coarse pixel back up. "
        f"Here a {cm} m map is sharpened to {fm} m using only the five surface types; SAM-Heat will do the same "
        "from 0.5 m photos. Scores are for land only.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Just enlarging {cm} m → {fm} m (R²)", f"{SCALE['r2_upsampled']:.2f}",
              help=f"Typical error {SCALE['rmse_upsampled']:.2f} °C")
    if "r2_types" in SCALE:
        k2.metric("Surface types alone (R²)", f"{SCALE['r2_types']:.2f}",
                  help=f"No coarse temperature used. Typical error {SCALE['rmse_types']:.2f} °C")
    k3.metric("Sharpened: surface types + coarse map (R²)", f"{SCALE['r2_sharpened']:.2f}",
              f"{SCALE['r2_sharpened'] - SCALE['r2_upsampled']:+.2f} vs enlarging",
              help=f"Typical error {SCALE['rmse_sharpened']:.2f} °C "
                   f"({SCALE['rmse_sharpened'] - SCALE['rmse_upsampled']:+.2f} °C vs enlarging)")
    k4.metric("Temperature vs radiance averaging, 270 m", f"{SCALE['aggdiff_mean_abs_270']:.3f} °C",
              help=f"Mean difference; up to {SCALE['aggdiff_max_abs_270']:.2f} °C at mixed pixels")

    # three panels on the same colour scale, zoomed on the city centre
    vmin, vmax = np.nanpercentile(day["2025"], [2, 98])
    hh, ww = day["2025"].shape
    win = (slice(hh // 2 - hh // 5, hh // 2 + hh // 5), slice(ww // 2 - ww // 5, ww // 2 + ww // 5))
    cols = st.columns(3)
    for col, (name, label) in zip(cols, [("scale_coarse.tif", f"Coarse input, ~{cm} m"),
                                         ("scale_sharp_90.tif", "Sharpened to 90 m"),
                                         ("scale_truth_90.tif", "Real Landsat, 90 m")]):
        col.image(rgba_continuous(load(name)[0][win], vmin, vmax, "inferno"), caption=label, width="stretch")
    st.caption("Note: Landsat's thermal band is about 100 m in reality, so the 'real' 90 m map has little "
               "fine detail to recover. SAM-Heat's 0.5 m maps will be checked by adding them up to satellite "
               "pixels and against ground temperature measurements.")
    st.caption(f"Day 2025, central Dubai, same colour scale ({vmin:.0f}–{vmax:.0f} °C). Surface-type "
               f"temperatures fitted at {cm} m: " + ", ".join(
                   f"{n.lower()} {t:.1f} °C" for n, t in zip(CLASSES, SCALE["class_temps_c"]) if t is not None) +
               ". Click the map to see the mixture inside any pixel.")
else:
    st.info("Run the new prepare_data.py to add this section.")

st.markdown("---")
st.subheader("What SAM-Heat sees: 0.5 m photos of the test area, 2019 vs 2025")
if exists("wayback_2019.jpg") and exists("wayback_2025.jpg"):
    b19 = base64.b64encode((DATA / "wayback_2019.jpg").read_bytes()).decode()
    b25 = base64.b64encode((DATA / "wayback_2025.jpg").read_bytes()).decode()
    slider = """
<div id="wrap" style="position:relative;width:100%;max-width:720px;aspect-ratio:1/1;margin:auto;user-select:none">
  <img src="data:image/jpeg;base64,B25" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover">
  <img id="top" src="data:image/jpeg;base64,B19"
       style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;clip-path:inset(0 50% 0 0)">
  <div id="bar" style="position:absolute;top:0;bottom:0;left:50%;width:3px;background:#fff;box-shadow:0 0 4px #000"></div>
  <span style="position:absolute;top:10px;left:10px;background:rgba(0,0,0,.6);color:#fff;padding:3px 8px;border-radius:4px;font:14px sans-serif">2019</span>
  <span style="position:absolute;top:10px;right:10px;background:rgba(0,0,0,.6);color:#fff;padding:3px 8px;border-radius:4px;font:14px sans-serif">2025</span>
  <input id="r" type="range" min="0" max="100" value="50"
         style="position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize">
</div>
<script>
  var r = document.getElementById('r'), t = document.getElementById('top'), b = document.getElementById('bar');
  r.addEventListener('input', function () {
    t.style.clipPath = 'inset(0 ' + (100 - r.value) + '% 0 0)';
    b.style.left = r.value + '%';
  });
</script>""".replace("B19", b19).replace("B25", b25)
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(slider, height=740)
    else:                              # older Streamlit
        components.html(slider, height=740)
    st.caption("Esri World Imagery Wayback, about 0.5 m per pixel, 1 km × 1 km in Dubai Hills (the cyan box "
               "on the map). Drag across the photo to compare. SAM-Heat will turn photos like these into "
               "0.5 m temperature maps.")
else:
    st.info("Run prepare_data.py to add the 0.5 m photos.")

st.caption("SAM-Heat master's thesis · Middlesex University Dubai · Data: USGS Landsat, NASA ECOSTRESS, "
           "ESA Sentinel-2. Values are summer composites; night results are preliminary.")
