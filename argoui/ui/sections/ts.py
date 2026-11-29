"""T-S: the temperature-salinity diagram, independent of the parameter pick."""

import streamlit as st

from ...charts.profile import ts_figure
from .. import theme


def render(cat, f):
    got = f.ts_samples()
    if got is None or got[0].empty:
        st.info("Salinity and temperature are not available for a T-S diagram.")
        return
    df, xn, yn = got
    if len(df) > 150_000:
        df = df.sample(150_000, random_state=0)
    theme.chart(ts_figure(df, xn, yn, title=f"{f.tag} · T-S diagram, colored by pressure (dbar)"))
    st.caption("Gray contours: potential density σ₀ (kg/m³). Water masses cluster along "
               "them." if xn == "SA" else
               "Practical salinity vs in-situ temperature (install gsw for σ₀ contours "
               "and absolute salinity).")
