Satellite Tracker & Dashboard
- Streamlit front-end
- Skyfield for orbital propagation
- Matplotlib for simple ground-track plotting (cartopy if available)
- Fetches TLE from Celestrak by NORAD ID (no API key)

Usage:
    streamlit run app.py
"""
import streamlit as st
import requests
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# skyfield
from skyfield.api import load, EarthSatellite, wgs84, N, W, E, S
# local helper
from tle_fetcher import fetch_tle_by_norad, parse_tle_lines

# Try to import cartopy for nicer basemap; otherwise fallback to simple plot
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    CARTOPY_AVAILABLE = True
except Exception:
    CARTOPY_AVAILABLE = False

st.set_page_config(layout="wide", page_title="Satellite Tracker Dashboard")
st.title("Satellite Tracker & Dashboard — Skyfield + Streamlit")

# Left panel: inputs
with st.sidebar:
    st.header("Satellite input")
    mode = st.radio("TLE input mode", ["Fetch by NORAD ID", "Paste TLE manually"])
    if mode == "Fetch by NORAD ID":
 norad_id = st.text_input("NORAD Catalog ID (e.g. 25544 for ISS)", value="25544")
        if st.button("Fetch TLE"):
            try:
                tle = fetch_tle_by_norad(norad_id)
                if tle:
                    tle_lines = tle
                else:
                    st.warning("No TLE found for that NORAD ID.")
                    tle_lines = None
            except Exception as e:
                st.error(f"Failed to fetch TLE: {e}")
                tle_lines = None
        else:
            tle_lines = None
    else:
        st.markdown("Paste TLE (two lines) or header+two lines:")
        manual = st.text_area("Paste TLE", height=140)
        tle_lines = None
        if manual and st.button("Use pasted TLE"):
            tle_lines = parse_tle_lines(manual)
st.markdown("---")
    st.header("Observer location")
    use_my_loc = st.checkbox("Use custom lat/lon (default: New Delhi approx.)", value=False)
    if use_my_loc:
        obs_lat = st.number_input("Observer latitude (deg)", value=28.6139, format="%.6f")
        obs_lon = st.number_input("Observer longitude (deg)", value=77.2090, format="%.6f")
    else:
        # default location (New Delhi) — change as you want
        obs_lat, obs_lon = 28.6139, 77.2090
    obs_elev_m = st.number_input("Observer elevation (m)", value=216.0)

    st.markdown("---")
    st.header("Plot / propagation settings")
    span_min = st.slider("Ground track span (minutes)", min_value=10, max_value=1440, value=90, step=10)
    step_s = st.slider("Propagation step (seconds)", min_value=10, max_value=600, value=30, step=10)
    show_next_pass = st.checkbox("Compute next pass over observer (next 48 hrs)", value=True)
    st.markdown("---")
    if st.button("Update / Plot") or tle_lines:
        st.session_state["trigger"] = datetime.utcnow().isoformat()
if "trigger" not in st.session_state:
    st.info("Enter a NORAD ID or paste a TLE, set observer location, and click Update / Plot.")
    st.stop()

# Resolve TLE
if not tle_lines:
    # try to use last fetched by sidebar 'Fetch TLE' button
    st.warning("No TLE lines available. Paste TLE or fetch using NORAD ID and press the button.")
    st.stop()

# create satellite
try:
    # tle_lines should be [name, line1, line2] or [line1, line2]
    if len(tle_lines) == 3:
        sat_name, l1, l2 = tle_lines
    elif len(tle_lines) == 2:
        sat_name = f"SAT_{tle_lines[0][-5:]}"
        l1, l2 = tle_lines
    else:
        st.error("TLE parse failed. Expect 2 or 3 lines.")
        st.stop()
satellite = EarthSatellite(l1, l2, sat_name, load.timescale())
except Exception as e:
    st.error(f"Skyfield failed to build satellite from TLE: {e}")
    st.stop()

ts = load.timescale()
now = datetime.utcnow()
t0 = ts.utc(now.year, now.month, now.day, now.hour, now.minute, now.second)

# propagate positions for ground track
minutes = int(span_min)
dt = int(step_s)
count = int((minutes * 60) / dt) + 1
times = [now + timedelta(seconds=i * dt) for i in range(count)]
t_times = ts.utc([t.year for t in times],
                 [t.month for t in times],
                 [t.day for t in times],
                 [t.hour for t in times],
                 [t.minute for t in times],
                 [t.second for t in times])
# compute subpoints
subpoints = [satellite.at(t).subpoint() for t in t_times]
lats = np.array([sp.latitude.degrees for sp in subpoints])
lons = np.where(lons > 180, lons - 360, lons)

# compute current position
current_sp = satellite.at(t0).subpoint()
cur_lat = current_sp.latitude.degrees
cur_lon = current_sp.longitude.degrees
cur_alt_km = current_sp.elevation.km

# Display basic info
col1, col2 = st.columns([1,2])
with col1:
    st.subheader("Satellite")
    st.write("Name:", sat_name)
    st.write("NORAD ID (approx):", norad_id if 'norad_id' in locals() else "N/A")
    st.write(f"Current lat, lon: {cur_lat:.4f}, {cur_lon:.4f}")
    st.write(f"Altitude (km): {cur_alt_km:.2f}")

with col2:
    st.subheader("Orbit info (propagation)")
    st.write(f"Propagating {minutes} minutes in steps of {dt} s → {count} points")
    st.write("Epoch (TLE epoch):", satellite.epoch.utc_strftime())
st.subheader("Ground track (matplotlib)")

fig = plt.figure(figsize=(10,5))
if CARTOPY_AVAILABLE:
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale('50m'))
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'))
    ax.gridlines(draw_labels=True)
    ax.set_global()
    ax.plot(lons, lats, transform=ccrs.Geodetic(), linewidth=1, label="Ground track")
    ax.scatter([cur_lon], [cur_lat], color='red', s=50, transform=ccrs.PlateCarree(), label="Current")
    ax.legend()
else:
    ax = plt.axes()
    ax.set_facecolor('#e0f7ff')
    ax.coastlines = None
    # simple grid and coastlines substitute: draw world map outline via built-in basemap is not used;
    # we draw lat/lon gridlines and plot scatter (user can add cartopy separately)
    ax.set_xlim(-180,180)
    ax.set_ylim(-90,90)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
 ax.set_title("Ground track (no cartopy installed)")
    ax.grid(True, linestyle='--', alpha=0.5)
    # plot track
    ax.plot(lons, lats, '-', linewidth=1, label='Ground track')
    ax.scatter([cur_lon], [cur_lat], color='red', s=40, label='Current pos')
    ax.legend()

st.pyplot(fig)

# Table of recent points
st.subheader("Propagated points (sample)")
df_points = pd.DataFrame({
    "utc_time": [t.utc_iso() for t in t_times[:min(50,len(t_times))]],
    "latitude_deg": lats[:min(50,len(lats))],
    "longitude_deg": lons[:min(50,len(lons))],
})
st.dataframe(df_points)

# Next pass calculation using Skyfield's find_events
if show_next_pass:
    st.subheader("Next pass over observer")
    obs = wgs84.latlon(obs_lat, obs_lon, elevation_m=obs_elev_m)
    t1 = ts.utc(now + timedelta(hours=48))
try:
        times_events, events = satellite.find_events(obs, t0, t1, altitude_degrees=10.0)
        # events: 0 = rise, 1 = culmination, 2 = set
        ev_map = {0: "rise", 1: "culmination", 2: "set"}
        ev_df = []
        for te, ev in zip(times_events, events):
            ev_df.append({
                "time_utc": te.utc_iso(),
                "event": ev_map.get(ev, str(ev)),
                "subpoint_lat": satellite.at(te).subpoint().latitude.degrees,
                "subpoint_lon": satellite.at(te).subpoint().longitude.degrees
            })
        ev_df = pd.DataFrame(ev_df)
        st.table(ev_df.head(10))
        if ev_df.shape[0] == 0:
            st.info("No passes found within next 48 hours above 10° elevation.")
    except Exception as e:
        st.error(f"Error computing passes: {e}")

st.markdown("---")
st.markdown("Tip: If you want a prettier world map, install `cartopy` and restart the app.")
