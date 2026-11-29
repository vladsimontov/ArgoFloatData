"""Trajectory: the float's drift track on a real basemap."""

import streamlit as st

from ...charts import maps


def render(cat, f):
    track = f.positions()
    if track.empty:
        st.info("No position data for this float.")
        return
    st.markdown(f"**{f.tag} · trajectory**")
    st.pydeck_chart(maps.trajectory_deck(track[["cycle", "lat", "lon"]]))
    st.caption("Green dot: launch · red dot: latest fix · blue line: drift track. "
               "Basemap © CARTO / OpenStreetMap.")
