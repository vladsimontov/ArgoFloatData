"""Overlay: several measurands on one pressure axis over a range of cycles."""

import streamlit as st

from ...charts.stacked import mean_profiles_figure
from ...floatdata import View
from ...science import region_label, stat_profile
from ..state import K, remembered


def render(cat, f):
    # the data view is chosen on Profile & Trend; read it even if that
    # section has not been drawn this session
    view = View.of(remembered(K.VIEW, View.ADJUSTED.value))
    st.subheader("Multi-measurand overlay")
    st.caption("Overlay measurands on one pressure axis, each with its own color-matched "
               "x-axis, over a chosen range of profiles. The float drifts, so narrowing "
               "the range isolates a region and time window. Set the range to a single "
               "profile for one cast.")
    cycles = f.cycles()
    if not cycles:
        st.info("This float has no cycle numbering to select a profile range.")
        return
    lo, hi = cycles[0], cycles[-1]
    c1, c2 = st.columns(2)
    if lo < hi:
        first, last = c1.slider("Profiles (cycle range)", lo, hi, (lo, hi),
                                help="Profile X to Profile Y. Set both to the same "
                                     "number for a single cast.")
    else:
        first = last = lo
        c1.caption(f"Only cycle {lo} is available.")
    opts = f.plottable()
    chosen = c2.multiselect(
        "Measurands to overlay (up to 4)", opts, max_selections=4,
        default=[p for p in ("TEMP", "PSAL", "DOXY") if p in opts][:3] or opts[:2],
        help=f"Each gets its own color and x-axis. Reads adjusted or real-time values "
             f"per the {view.value} data view (set on Profile & Trend); QC filtering is "
             "controlled below.")
    k1, k2 = st.columns(2)
    qc = k1.checkbox("Apply QA/QC filtering", value=view.qc,
                     help="On: drop levels flagged questionable or bad (QC 3, 4, 9). "
                          "Off: plot every reported level, flags and all, for this "
                          "overlay only. Turn it off to see what the QC screened out.")
    band = k2.checkbox("Show ±1σ spread", value=True,
                       help="Shade each measurand to plus or minus one standard "
                            "deviation across the selected profiles, so you can see how "
                            "variable the water column was over that window.")
    if not chosen:
        st.info("Pick one or more measurands to overlay.")
        return
    profiles = []
    for m in chosen:
        df, _pcol, vcol = f.samples(m, adjusted=view.adjusted, qc=qc)
        if df.empty:
            continue
        sub = df[df["cycle"].between(first, last)]
        stats = stat_profile(sub["pres"], sub["value"])
        if stats is not None:
            profiles.append((m, *stats, f.units(vcol)))
    if not profiles:
        st.warning(f"No data for these measurands over profiles {first} to {last}. Try "
                   "a wider range or different measurands.")
        return
    st.plotly_chart(mean_profiles_figure(profiles, band), width="stretch")
    start, end, mlat, mlon = f.window_summary(first, last)
    bits = [f"Profiles {first} to {last}"]
    if start is not None:
        bits.append(f"{start:%Y-%m-%d} to {end:%Y-%m-%d}")
    if mlat is not None:
        bits.append(f"near {region_label(mlat, mlon, sep=' ')}")
    st.caption(" · ".join(bits) + ". Lines are the mean over the selected profiles, "
               "shaded to ±1 standard deviation; each measurand keeps its own color and "
               "x-axis.")
