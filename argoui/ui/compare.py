"""Compare page: two or three floats side by side."""

import pandas as pd
import streamlit as st

from .. import gdac
from ..charts.compare import (distance_traces, median_profiles_figure,
                              over_time_figure, value_traces)
from ..config import COMPARE_MAX
from ..floatdata import VIEW_LABELS, View
from ..science import KM_TO_MI, binned_median, haversine_km, region_label
from . import services, theme
from .state import K, remember

PREFERRED = ("TEMP", "PSAL", "CT", "PT", "DOXY")


def render():
    cat = services.catalog()
    st.title("Compare floats")
    st.caption("Median vertical profiles of two or three floats on a shared pressure "
               "axis: each level is that float's median across its whole record, so this "
               "is a climatological comparison, good for spotting sensor offsets and "
               "water-mass contrasts.")
    wmos = _compare_list()
    if len(wmos) < 2:
        st.info("Name at least two floats to compare. Tip: the float view on the Explore "
                "page has an 'Add to Compare List' button that collects floats here as "
                "you browse.")
        return
    loaded, notes = _load(cat, wmos)
    if len(loaded) < 2:
        for n in notes:
            st.info(n)
        return
    _summary(cat, loaded)
    common = sorted(set.intersection(*[set(f.plottable()) for f, _t in loaded])
                    - {"PRES", "MTIME"})
    if not common:
        st.warning("These floats share no plottable parameters.")
        for n in notes:
            st.info(n)
        return
    param, view = _controls(common)
    for k, v in (("wmos", ".".join(f.wmo for f, _t in loaded)), ("var", param)):
        if st.query_params.get(k) != v:
            st.query_params[k] = v          # the URL names this comparison
    pal = theme.palette()

    series = []
    for f, typ in loaded:
        df, _p, _v = f.frame(param, view)
        if df.empty:
            notes.append(f"{f.wmo}: no {param} data under this view")
            continue
        series.append((f"{f.wmo} ({typ})", f.wmo, binned_median(df["pres"], df["value"], 10)))
    if series:
        st.plotly_chart(median_profiles_figure(series, param=param, palette=pal),
                        width="stretch")
        st.caption("Median value per 10 dbar pressure bin across each float's full "
                   "record · the page URL names this comparison, so it is shareable. "
                   "Floats from different regions or seasons will differ for perfectly "
                   "good reasons.")
    _over_time(loaded, param, view, notes, pal)
    for n in notes:
        st.info(n)


def _compare_list():
    """The compare list (filled by 'Add to Compare List', deep links or this
    box) drives the text box, and edits flow back. The box's widget state is
    dropped while another page renders, so the plain list is the durable
    store and the box reseeds from it."""
    ss = st.session_state
    cl = ss.get(K.COMPARE, [])
    if ss.get("_cmp_sync") != tuple(cl) or "cmp_page_wmos" not in ss:
        ss["_cmp_sync"] = tuple(cl)
        ss["cmp_page_wmos"] = ", ".join(cl)
    text = st.text_input(
        "Floats to compare (two or three WMOs, comma separated)", key="cmp_page_wmos",
        placeholder="e.g. 6903132, 1902304",
        help="Each float's profile file is fetched from the GDAC on demand and cached, "
             "so the first load of a new float downloads its file (often ~10 MB).")
    wmos = list(dict.fromkeys(w for w in text.replace(",", " ").split() if w))[:COMPARE_MAX]
    ss[K.COMPARE] = wmos
    ss["_cmp_sync"] = tuple(wmos)
    return wmos


def _load(cat, wmos):
    loaded, notes = [], []
    for w in wmos:
        if not cat.has(w):
            notes.append(f"{w}: not in the index")
            continue
        rel = gdac.profile_rel(cat.row(w), w)
        if not gdac.cached_size(services.root(), rel):
            with st.spinner(f"Fetching float {w} from the GDAC…"):
                if services.fetch(rel) is not gdac.Fetch.OK:
                    notes.append(f"{w}: could not fetch its profile file")
                    continue
        f = services.load_float(cat, w, rel)
        loaded.append((f, f.type_label))
    return loaded, notes


def _summary(cat, loaded):
    """Who is being compared, then how far apart they are in space and time."""
    rows = []
    for f, typ in loaded:
        lat, lon = f.meta("last_lat"), f.meta("last_lon")
        rows.append({
            "WMO": f.wmo, "type": typ,
            "platform": f.meta("platform_type") or "-",
            "project": f.meta("project_name") or "-",
            "launched": f.meta("launch"), "last profile": f.meta("last"),
            "profiles": f.meta("n_profiles"),
            "approx region": (region_label(float(lat), float(lon), sep=" ")
                              if lat is not None and lon is not None else "-"),
            "_lat": lat, "_lon": lon})
    st.dataframe(
        pd.DataFrame(rows).drop(columns=["_lat", "_lon"]), width="stretch",
        hide_index=True,
        column_config={
            "launched": st.column_config.DatetimeColumn(
                "launched", format="YYYY-MM-DD",
                help="Deployment date from the float's meta file."),
            "last profile": st.column_config.DatetimeColumn("last profile",
                                                            format="YYYY-MM-DD"),
            "profiles": st.column_config.NumberColumn("profiles", format="%d")})
    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            bits = []
            if None not in (a["_lat"], a["_lon"], b["_lat"], b["_lon"]):
                km = float(haversine_km(a["_lat"], a["_lon"], b["_lat"], b["_lon"]))
                bits.append(f"last fixes {km:,.0f} km ({km * KM_TO_MI:,.0f} mi) apart")
            if a["launched"] is not None and b["launched"] is not None:
                bits.append(f"launched {abs((a['launched'] - b['launched']).days):,} "
                            "days apart")
            if bits:
                pairs.append(f"**{a['WMO']} vs {b['WMO']}**: " + " · ".join(bits))
    if pairs:
        st.markdown("  \n".join(pairs))
        st.caption("Distances compare each float's last known fix. Floats drift, so this "
                   "is where they were last heard from, not a full-history separation.")


def _controls(common):
    ss = st.session_state
    pending = ss.pop(K.PENDING_CMP_VAR, None)
    if pending in common:
        ss["cmp_page_var"] = pending
    c1, c2 = st.columns(2)
    default = next((p for p in PREFERRED if p in common), common[0])
    param = remember(c1.selectbox, "Parameter", common, key="cmp_page_var",
                     default=default, valid=lambda p: p in common,
                     help="Only parameters every compared float carries, TEOS-10 "
                          "derived fields included.")
    label = remember(c2.radio, "Data view", VIEW_LABELS, key="cmp_page_view",
                     default=View.ADJUSTED.value, valid=lambda v: v in VIEW_LABELS,
                     horizontal=True, help="Same meaning as in Profile & Trend.")
    return param, View(label)


def _over_time(loaded, param, view, notes, pal):
    """The parameter at one pressure over time, with the floats' separation on
    a shared time axis, so zooming one panel zooms the other."""
    st.markdown(f"**Over time · {param} at a pressure horizon, with distance apart**")
    pres = st.number_input(
        "Pressure horizon (dbar)", min_value=0.0, max_value=6000.0, value=100.0,
        step=50.0, key="cmp_ts_pres",
        help="Each profile contributes its sample nearest this pressure (within 25 dbar "
             "or 10 percent, whichever is larger), so the floats are compared at the "
             "same depth over time.")
    values = []
    for f, typ in loaded:
        df, _p, _v = f.frame(param, view)
        if df.empty or "time" not in df.columns:
            continue
        df = df.dropna(subset=["time"]).assign(dp=lambda d: (d["pres"] - pres).abs())
        if df.empty:
            continue
        near = df.loc[df.groupby("time")["dp"].idxmin()]
        near = near[near["dp"] <= max(25.0, 0.1 * pres)].sort_values("time")
        if near.empty:
            notes.append(f"{f.wmo}: no samples near {pres:.0f} dbar")
            continue
        values.append((f"{f.wmo} ({typ})", f.wmo, near))
    pairs = []
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            fa, fb = loaded[i][0], loaded[j][0]
            pa, pb = fa.positions(), fb.positions()
            if pa.empty or pb.empty:
                continue
            m = pd.merge_asof(pa.dropna(subset=["time"]).sort_values("time")[["time", "lat", "lon"]],
                              pb.dropna(subset=["time"]).sort_values("time")[["time", "lat", "lon"]],
                              on="time", direction="nearest",
                              tolerance=pd.Timedelta("15D"), suffixes=("_a", "_b")).dropna()
            if m.empty:
                notes.append(f"{fa.wmo} vs {fb.wmo}: their records do not overlap in "
                             "time, so there is no separation to plot")
                continue
            pairs.append((f"{fa.wmo} vs {fb.wmo}", pd.DataFrame({
                "time": m["time"],
                "km": haversine_km(m["lat_a"].to_numpy("float64"),
                                   m["lon_a"].to_numpy("float64"),
                                   m["lat_b"].to_numpy("float64"),
                                   m["lon_b"].to_numpy("float64"))})))
    if not values and not pairs:
        return
    overlay = False
    if values and pairs:
        overlay = st.toggle(
            "Overlay distance on the measurand panel", value=False, key="cmp_overlay_dist",
            help="On: one panel, the measurand on the left axis and the floats' "
                 "separation on the right axis (gray). Off: two stacked panels with a "
                 "shared time axis. The two scales are unrelated, so the overlay is off "
                 "by default.")
    st.plotly_chart(over_time_figure(value_traces(values, pal), distance_traces(pairs, pal),
                                     param=param, pressure=pres, overlay=overlay),
                    width="stretch")
    if values and pairs and overlay:
        st.caption(f"{param} at {pres:.0f} dbar on the left axis; the gray line is the "
                   "floats' separation on the right axis (km, hover for miles). The two "
                   "scales are unrelated, so read each line against its own axis.")
    elif values and pairs:
        st.caption("Shared time axis: zooming either panel zooms both. Top: one point per "
                   "profile, the sample nearest the chosen pressure (gaps mean the float "
                   "skipped that depth or failed the data view). Bottom: great-circle "
                   "distance between surfacing positions, each profile paired with the "
                   "other float's nearest-in-time profile within 15 days; hover for miles.")
    elif values:
        st.caption("One point per profile: the sample nearest the chosen pressure. Gaps "
                   "mean the float skipped that depth or its values failed the selected "
                   "data view.")
    else:
        st.caption("Great-circle distance between surfacing positions, pairing each "
                   "profile with the other float's nearest-in-time profile (within 15 "
                   "days). Hover for miles.")
