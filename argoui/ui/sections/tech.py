"""Tech: engineering telemetry from the float's <wmo>_tech.nc."""

import pandas as pd
import streamlit as st

from ... import gdac
from ...charts.fleet import line_figure
from .. import services, theme
from ..state import remember


def render(cat, f):
    st.caption("Engineering telemetry from the float's tech file: battery voltages, pump "
               "activity and cycle timings, straight from the GDAC. Parameter names vary "
               "by float model and DAC, so the list below is whatever this float "
               "actually reports.")
    if not f.dac:
        st.info("This float's data centre is unknown, so its tech file can't be found.")
        return
    rel = gdac.tech_rel(f.dac, f.wmo)
    if gdac.cached_size(services.root(), rel):
        status = gdac.Fetch.OK
    else:
        with st.spinner("Fetching the tech file from the GDAC…"):
            status = services.fetch(rel)
    if status is gdac.Fetch.MISSING:
        st.info("The GDAC has no tech file for this float.")
        return
    if status is gdac.Fetch.UNREACHABLE:
        st.warning("Couldn't reach the GDAC for the tech file. This looks like a "
                   "connection problem; try again in a moment.")
        return
    tech = services.tech(gdac.local(services.root(), rel))
    if tech is None or tech.empty:
        st.info("This float's tech file has no readable technical parameters.")
        return
    c1, c2 = st.columns(2)
    c1.metric("Technical parameters", f"{tech['name'].nunique():,}")
    c2.metric("Cycles covered", f"{int(tech['cycle'].nunique()):,}")
    numeric = tech[pd.notna(tech["num"])]
    names = sorted(numeric["name"].unique())
    if not names:
        st.info("No numeric technical parameters to plot; the raw values are in the "
                "table below.")
    else:
        battery = [n for n in names if "VOLT" in n.upper() or "BATTER" in n.upper()]
        name = remember(st.selectbox, "Technical parameter", names, key="tech_param",
                        default=battery[0] if battery else names[0],
                        valid=lambda n: n in names,
                        help="Numeric parameters only. Battery voltages are the usual "
                             "health check: a steady decline is normal ageing, a sharp "
                             "drop is trouble.")
        sub = numeric[numeric["name"] == name].sort_values("cycle")
        st.plotly_chart(line_figure(sub["cycle"], sub["num"], x_title="cycle",
                                    y_title=name,
                                    color=theme.palette().type_color("Core")),
                        width="stretch")
    with st.expander("All technical parameters at the latest cycle"):
        latest = tech[tech["cycle"] == tech["cycle"].max()][["name", "value"]]
        st.dataframe(latest.reset_index(drop=True), width="stretch", height=300,
                     hide_index=True)
