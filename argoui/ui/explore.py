"""Explore page: find floats in the sidebar, see them on a map and in a
table, and open one on its own page.

The open float lives in one plain session key (state.K.OPEN). A map click, a
table row, an example chip, the watchlist and a deep link all set it through
callbacks; the app then switches to the float page. Coming back (the browser
back button or "Back to results") finds the same search, with the float you
opened pinned to the top of the table and highlighted.
"""

import functools

import numpy as np
import pandas as pd
import streamlit as st

from .. import config
from ..catalog import Query, exact_sensor_model
from ..charts import maps
from . import nav, services, sidebar, theme
from .state import K, bump_table, open_float, remember, selection, sync_watch_param

ANY = "(any)"

CHIPS = (
    ("bgc", "BGC veteran", ":material/science:",
     "An active biogeochemical float measuring oxygen and chlorophyll, with one "
     "of the longest records in the array"),
    ("deep", "Deep diver", ":material/water:",
     "An active Deep Argo float, built to profile far below the usual 2,000 m"),
    ("long", "Longest record", ":material/timeline:",
     "The float with the most reported profiles in the whole index"),
)

# readable headers over the search() columns
COLUMNS = {
    "wmo": st.column_config.TextColumn("WMO"),
    "status": st.column_config.TextColumn(
        "status", help=f"Active = reported a profile within {config.ACTIVE_DAYS} days. "
                       "Floats surface about every 10 days, so a longer gap almost "
                       "always means the float has stopped."),
    "last profile": st.column_config.DatetimeColumn("last profile", format="YYYY-MM-DD"),
    "profiles": st.column_config.NumberColumn(
        "profiles", format="%d", help="How many profiles (dives) the float has reported."),
    "km away": st.column_config.NumberColumn(
        "km away", format="%.0f km",
        help="Distance from your search point to the float's last known fix."),
    "matched on": st.column_config.TextColumn(
        "matched on", help="What your search hit: a sensor serial, the float serial, "
                           "or the WMO."),
    "float_serial_no": st.column_config.TextColumn("float serial"),
    "dac": st.column_config.TextColumn(
        "DAC", help="The national Data Assembly Centre that processes the float."),
    "n_sensors": st.column_config.NumberColumn(
        "sensors", format="%d", help="How many of the float's sensors match the search "
                                     "(all of them when browsing without a model filter)."),
    "sensor_models": st.column_config.TextColumn("sensor models"),
}


def render():
    cat = services.catalog()
    # links are read once per session (state.apply_deep_links); a float's
    # ?wmo= left on this page's address (going back from a float) would
    # otherwise reopen that float on a reload
    for k in ("wmo", "var"):
        if k in st.query_params:
            st.query_params.pop(k)
    sync_watch_param()
    st.title("Argo Float Data Explorer")
    st.caption("Search by WMO, serial number, sensor, program or position in the "
               "sidebar, or click a float on the map.")
    _header_links()
    q = _sidebar(cat)
    _results(cat, q, services.search(q))


def _header_links():
    new, silent = services.churn()
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    with c1:
        nav.link("fleet", f"This week: {len(new)} new float(s), {len(silent)} fell silent. "
                          "Charts and history are on the Fleet overview.",
                 icon=":material/monitoring:")
    with c2.popover("Example floats", icon=":material/auto_awesome:", width="stretch",
                    help="A hand-picked float in one click, chosen live from the index."):
        picks, pool = services.showcase()
        for key, label, icon, blurb in CHIPS:
            if key in picks:
                st.button(label, icon=icon, help=f"{blurb} · WMO {picks[key]}",
                          key=f"chip_{key}", on_click=open_float, args=(picks[key],),
                          width="stretch")
        if pool:
            st.button("Surprise me", icon=":material/casino:", key="chip_random",
                      help="A random float from the active array, different every time",
                      on_click=open_float, args=(str(np.random.choice(pool)),),
                      width="stretch")


# ---------------------------------------------------------------- sidebar --
def _sidebar(cat):
    """Draw the search, filters and watchlist; return the Query. Every input
    remembers its value, so a trip to another page keeps the search."""
    sb = st.sidebar
    sb.header("Find a float")
    # A WMO or a serial IDENTIFIES a float, so it is one free-text box; type,
    # model, program and place FILTER a set. 17106 could be either a WMO or a
    # serial, so both are searched and the results say which one hit.
    text = remember(
        sb.text_input, "WMO or serial number", key=K.SEARCH, default="",
        placeholder="e.g. 6903132 or 17106",
        help="One box for either: matches a WMO, a sensor serial or a float serial "
             "(case-insensitive, any part of it). When exactly one float matches, it "
             "opens straight away.")

    sb.markdown("**Filters**", help="Narrow what you browse; they combine. A WMO or "
                                    "serial in the box above ignores them.")

    def pick(label, options, key, help):
        opts = [ANY, *options]
        v = remember(sb.selectbox, label, opts, key=key, default=ANY,
                     valid=lambda x: x in opts, help=help)
        return None if v == ANY else v

    ftype = pick("Float type", cat.float_types, "type_q",
                 "Core = temperature/salinity. BGC = biogeochemical sensors on board. "
                 "Deep = profiles below 4000 m (SBE61 floats reach 6000 m).")
    model = pick("Sensor model", cat.sensor_models, "model_q",
                 "e.g. SBE41, SBE41CP or SBE61 for the CTD.")
    project = pick("Project / program", cat.projects, "project_q",
                   "The program that owns the float (Argo Australia, SOCCOM, GO-BGC, ...). "
                   "Type to search the list.")
    labels, groups = services.pi_people()
    person = pick("Principal investigator", labels, "pi_q",
                  "One entry per person: spelling variants and multi-PI teams are "
                  "grouped, so a person matches their solo and team floats. Type to "
                  "search.")
    dac = pick("DAC (data centre)", cat.dacs, "dac_q",
               "The national Data Assembly Centre that processes the float (aoml = US, "
               "coriolis = France, csiro = Australia, jma = Japan, bodc = UK, ...).")
    active = remember(
        sb.checkbox, "Active floats only", key="active_q", default=True,
        help=f"Reported within {config.ACTIVE_DAYS} days. Untick for historical work.")

    where = remember(
        sb.radio, "Where", ["Anywhere", "Near a position"], key="where_q",
        default="Anywhere", horizontal=True,
        help="Near a position keeps floats whose last known fix is within a radius "
             "of a point.")
    near = _near_inputs(sb) if where == "Near a position" else None
    sidebar.watchlist(cat)
    sidebar.footer()
    return Query(text=text.strip(), float_type=ftype, sensor_model=model,
                 project=project,
                 pi_values=None if person is None else groups.get(person, frozenset()),
                 dac=dac, active_only=bool(active), near=near)


def _near_inputs(sb):
    ss = st.session_state
    regions = ["(custom)", *config.REGIONS]
    region = remember(sb.selectbox, "Jump to a region", regions, key="region_q",
                      default=config.REGION_DEFAULT, valid=lambda r: r in regions,
                      help="Well-sampled spots to explore. Picking one fills in the "
                           "coordinates and radius below, which you can then adjust.")
    # a region seeds the coordinate widgets BEFORE they exist this run
    if region != "(custom)" and region != ss.get("_last_region"):
        ss["_last_region"] = region
        ss["lat_q"], ss["lon_q"], ss["radius_q"] = config.REGIONS[region]
    d_lat, d_lon, d_r = config.REGIONS[config.REGION_DEFAULT]
    c1, c2 = sb.columns(2)
    lat = remember(c1.number_input, "Latitude", key="lat_q", default=d_lat,
                   min_value=-90.0, max_value=90.0, step=0.5, format="%.2f")
    lon = remember(c2.number_input, "Longitude", key="lon_q", default=d_lon,
                   min_value=-180.0, max_value=180.0, step=0.5, format="%.2f")
    radius = remember(sb.slider, "Within (km)", key="radius_q", default=d_r,
                      min_value=25, max_value=3000, step=25)
    return float(lat), float(lon), float(radius)


# ---------------------------------------------------------------- results --
def _results(cat, q, res):
    ss = st.session_state
    n = len(res)
    st.markdown(f"#### Matches · {n:,} float{'s' if n != 1 else ''}")
    if q.is_lookup and n == 0:
        model = exact_sensor_model(cat, q.text)
        if model:
            st.info(f"**{q.text}** is a sensor model, not a WMO or serial number. Set "
                    f"**Sensor model** to `{model}` in the sidebar filters to list every "
                    "float carrying one.")
        else:
            st.info(f"No float matches **{q.text}**. This box takes a WMO or a serial "
                    "number; for a sensor model or a float type, use the filters. "
                    "Serial formats vary by DAC, so try a shorter fragment.")
    elif q.is_lookup:
        st.caption(f"Looking up “{q.text}” across the whole array (filters are ignored "
                   "for a direct lookup). Clear the box to browse again.")

    # a lookup that names exactly one float opens it, once per new search
    # text, so coming back to the results does not bounce straight out again
    previous = ss.get("_last_lookup")
    ss["_last_lookup"] = q.text
    if q.is_lookup and n == 1 and q.text != previous:
        open_float(res["wmo"].iloc[0])
        ss.pop(K.GOTO, None)
        nav.go_float(res["wmo"].iloc[0])

    token = abs(hash(q)) % 10**8
    if ss.get("_search_sig") != token:
        first_load = "_search_sig" not in ss
        ss["_search_sig"] = token
        bump_table()
        if not first_load:           # bring the new results into view
            theme.scroll_to(["[data-testid='stDeckGlJsonChart']",
                             "[data-testid='stDataFrame']"], token, tries=12)
    if n:
        _map(res, q, token)
        _table(res, q)


def _on_map(key):
    hits = (selection(st.session_state.get(key)).get("objects") or {}).get("hits") or []
    if hits:
        open_float(str(hits[0].get("wmo")))


def _map(res, q, token):
    near = None if q.is_lookup else q.near       # a direct lookup ignores the place
    cols = ["wmo", "type", "lat", "lon"] + (["km away"] if near else [])
    pts = res[cols].dropna(subset=["lat", "lon"])
    if pts.empty:
        return
    key = f"matches_map_{token}"         # a new search mounts a fresh, refitted map
    st.pydeck_chart(maps.results_deck(pts, near=near), height=420, key=key,
                    on_select=functools.partial(_on_map, key),
                    selection_mode="single-object")
    st.markdown(maps.legend_html(pts, near=bool(near)), unsafe_allow_html=True)
    where = (f"within {near[2]:,.0f} km of ({near[0]:.2f}, {near[1]:.2f})" if near
             else "at their last known position")
    st.caption(f"{len(pts):,} float(s) {where} · click one to open it.")


def _on_table(key):
    rows = selection(st.session_state.get(key)).get("rows") or []
    order = st.session_state.get(K.SHOWN, [])
    if rows and rows[0] < len(order):
        open_float(order[rows[0]])


def _table(res, q):
    ss = st.session_state
    show = res.drop(columns=["lat", "lon"])
    open_wmo = ss.get(K.OPEN)
    pinned = open_wmo is not None and (show["wmo"] == open_wmo).any()
    if pinned:
        show = pd.concat([show[show["wmo"] == open_wmo], show[show["wmo"] != open_wmo]],
                         ignore_index=True)
    order = show["wmo"].tolist()
    if order != ss.get(K.SHOWN):
        # the selection is a row index, so a new order would point a stale
        # tick at the wrong float
        ss[K.SHOWN] = order
        bump_table()
    sty = show.style
    if "matched on" in show.columns:
        sty = sty.set_properties(subset=["matched on"],
                                 **{"background-color": "#fff3cd", "color": "#663c00"})
    if pinned:
        # explicit colors so the highlight holds in light and dark mode
        sty = sty.apply(lambda r: (["background-color:#c3ecd0; color:#0b6b3a"] * len(r)
                                   if r.name == 0 else [""] * len(r)), axis=1)
    st.caption("Or tick a row's checkbox to open that float."
               + (" The highlighted column shows what your search matched."
                  if q.is_lookup else "")
               + (f" Float {open_wmo}, opened last, is pinned to the top." if pinned
                  else ""))
    key = f"matches_table_{ss.get(K.TABLE_VER, 0)}"
    st.dataframe(sty, width="stretch", height=260, hide_index=True, key=key,
                 on_select=functools.partial(_on_table, key),
                 selection_mode="single-row", column_config=COLUMNS)
