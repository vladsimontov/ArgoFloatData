"""Explore page: find floats in the sidebar, see them on a map and in a
table, open one.

The open float lives in one plain session key (state.K.OPEN). A map click, a
table row, the picker, an example chip, the watchlist and a deep link all
write that key through callbacks, which run before the next script run, so
the map, the table highlight and the picker always agree on the same run.
"""

import functools

import numpy as np
import pandas as pd
import streamlit as st

from .. import config
from ..catalog import Query, exact_sensor_model
from ..charts import maps
from . import float_view, nav, services, theme
from .state import K, bump_table, open_float, remember, selection, toggle_watch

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


def render():
    cat = services.catalog()
    st.title("Argo Float Data Explorer")
    st.caption("Search the global Argo array by WMO, serial number, sensor, program "
               "or position (sidebar), or click a float on the map below.")
    _header_links()
    q = _sidebar(cat)
    wmo = _results(cat, q, services.search(q))
    if wmo is None:
        st.query_params.pop("wmo", None)
        st.query_params.pop("var", None)
        st.session_state.pop("_focus_wmo", None)
        return
    float_view.render(cat, wmo)


def _header_links():
    new, silent = services.churn()
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    label = (f"This week: {len(new)} new float(s), {len(silent)} fell silent. "
             "Charts and history live in the Fleet overview.")
    fleet = nav.page("fleet")
    if fleet is not None:
        c1.page_link(fleet, label=label, icon=":material/monitoring:")
    else:
        c1.caption(label)
    with c2.popover("Example floats", icon=":material/auto_awesome:", width="stretch",
                    help="A hand-picked float in one click, chosen live from the "
                         "index. Nothing downloads until you pick one."):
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
        help="One box for either. Matches a WMO, a SENSOR_SERIAL_NO or a "
             "FLOAT_SERIAL_NO (case-insensitive substring), and the results say "
             "which one matched. Argo has no serial-to-float index, so this one "
             "is built from every float's meta.nc.")

    sb.markdown("**Filters**")
    sb.caption("Narrow what you browse. They combine.")

    def pick(label, options, key, help):
        opts = [ANY, *options]
        v = remember(sb.selectbox, label, opts, key=key, default=ANY,
                     valid=lambda x: x in opts, help=help)
        return None if v == ANY else v

    ftype = pick("Float type", cat.float_types, "type_q",
                 "Core = temperature/salinity. BGC = biogeochemical sensors on board. "
                 "Deep = profiles below 4000 m (SBE61 floats reach 6000 m). Matches "
                 "the type column in the results.")
    model = pick("Sensor model", cat.sensor_models, "model_q",
                 "e.g. SBE41, SBE41CP for the CTD.")
    project = pick("Project / program", cat.projects, "project_q",
                   "The program that owns the float, from its meta file: national "
                   "programs (Argo Australia, J-ARGO), missions (SOCCOM, GO-BGC), and "
                   "others. Type to search the list.")
    labels, groups = services.pi_people()
    person = pick("Principal investigator", labels, "pi_q",
                  "One entry per person, sorted by surname: spelling variants, "
                  "initials and multi-PI teams are grouped by surname and first "
                  "initial. Picking a person matches every float that names them, "
                  "alone or in a team. Type to search.")
    dac = pick("DAC (data centre)", cat.dacs, "dac_q",
               "The national Data Assembly Centre that processes the float: a rough "
               "country/agency proxy (aoml = US, coriolis = France, csiro = "
               "Australia, jma = Japan, bodc = UK, ...).")
    active = remember(
        sb.checkbox, "Active floats only", key="active_q", default=True,
        help=f"A float is active if it reported within {config.ACTIVE_DAYS} days. "
             "Argo floats surface about every 10 days, so a longer gap almost always "
             "means it has stopped. Untick for historical work. Ignored when you "
             "look up a float by WMO or serial, so a dead float is never hidden "
             "from a direct search.")

    sb.markdown("**Where**")
    where = remember(
        sb.radio, "Where", ["Anywhere", "Near a position"], key="where_q",
        default="Anywhere", label_visibility="collapsed",
        help="Anywhere maps every float matching your filters, worldwide: the whole "
             "live array by default. Near a position narrows to floats whose LAST "
             "KNOWN fix is inside a radius of a point. The index stores each "
             "float's last fix, so either way this is 'what was last seen here', "
             "not 'what has ever sampled here'.")
    near = _near_inputs(sb) if where == "Near a position" else None

    sb.divider()
    sb.caption(f":material/bug_report: [Report a bug or request a feature]"
               f"({config.NEW_ISSUE_URL})")
    sb.caption(
        "Data: **International Argo Program** and its member nations, freely "
        f"shared under [CC BY 4.0]({config.CC_BY_URL}). "
        f"[doi.org/10.17882/42182]({config.ARGO_DOI_URL}). With thanks; see "
        "**About** for the acknowledgements.")
    _watchlist(cat)
    sb.divider()
    sb.caption(f"**[Data API]({config.API_DOCS_URL})** · query the whole index "
               "(floats, sensors, serial numbers) over plain HTTP with DuckDB or "
               "pandas. Free, no key, refreshed daily.")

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
                      min_value=25, max_value=3000, step=25,
                      help="Great-circle distance from the point above.")
    return float(lat), float(lon), float(radius)


def _watchlist(cat):
    wl = st.session_state.get(K.WATCH, [])
    if not wl:
        return
    sb = st.sidebar
    sb.markdown("**Watchlist**")
    sb.caption("Carried in the page URL: bookmark the page to keep the list. A red "
               "dot means the float has stopped reporting.")
    for w in list(wl):
        status = cat.status(w, services.today())
        dot = {"active": ":green[●]", "inactive": ":red[●]"}.get(status, ":gray[●]")
        r = cat.row(w)
        last = r["last"] if r is not None else pd.NaT
        c1, c2 = sb.columns([5, 1])
        c1.button(f"{dot} {w}" + (f" · {last:%Y-%m-%d}" if pd.notna(last) else ""),
                  key=f"watch_open_{w}", on_click=open_float, args=(w,), width="stretch",
                  help="Open this float. The date is its last reported profile.")
        c2.button("✕", key=f"watch_del_{w}", on_click=toggle_watch, args=(w,),
                  help="Remove from the watchlist.")


# ---------------------------------------------------------------- results --
def _results(cat, q, res):
    """Header, map and table for the matches, then the picker. Returns the
    open float's WMO, or None."""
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
                    "number; for a sensor model or a float type, use the filters below "
                    "it. Serial formats vary by DAC, so try a shorter fragment.")
    elif q.is_lookup:
        st.caption(f"Looking up “{q.text}” across the whole array. Filters are ignored "
                   "for a direct lookup, so a float you name is never hidden by a filter "
                   "you forgot was on. Clear the box to browse again.")

    token = abs(hash(q)) % 10**8
    if ss.get("_search_sig") != token:
        first_load = "_search_sig" not in ss
        ss["_search_sig"] = token
        ss.pop(K.PIN, None)
        bump_table()
        # bring the results into view when the search CHANGES (not on first
        # load, and not when the change came with a float to open)
        pending = ss.get(K.OPEN) and ss.get(K.OPEN) != ss.get("_focus_wmo")
        if not first_load and not pending:
            theme.scroll_to(["[data-testid='stDeckGlJsonChart']",
                             "[data-testid='stDataFrame']"], token, tries=12)

    wmos = res["wmo"].tolist()
    if ss.get(K.OPEN) not in wmos:
        ss[K.OPEN] = None
    if n:
        _map(res, q, token)
        _table(res, q)
    return _picker(wmos)


def _on_map(key):
    hits = (selection(st.session_state.get(key)).get("objects") or {}).get("hits") or []
    if hits:
        wmo = str(hits[0].get("wmo"))
        st.session_state[K.OPEN] = wmo
        st.session_state[K.PIN] = wmo        # its row is usually far below the fold
        bump_table()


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
    where = (f"Each float's last known fix within {near[2]:,.0f} km of "
             f"({near[0]:.2f}, {near[1]:.2f})" if near else
             f"The {len(pts):,} float(s) matching your search, at their last known fix")
    st.caption(f"{where} · click a float to open it. Floats drift, so a fix is where "
               "it was last heard from, not where it is now.")


def _on_table(key):
    rows = selection(st.session_state.get(key)).get("rows") or []
    order = st.session_state.get(K.SHOWN, [])
    if rows and rows[0] < len(order):
        st.session_state[K.OPEN] = order[rows[0]]


def _table(res, q):
    ss = st.session_state
    show = res.drop(columns=["lat", "lon"])
    pin = ss.get(K.PIN)
    if pin is not None and (show["wmo"] == pin).any():
        show = pd.concat([show[show["wmo"] == pin], show[show["wmo"] != pin]],
                         ignore_index=True)
    order = show["wmo"].tolist()
    if order != ss.get(K.SHOWN):
        # the selection is a row index, so a new order would point a stale
        # tick at the wrong float
        ss[K.SHOWN] = order
        bump_table()
    open_wmo = ss.get(K.OPEN)
    hl = order.index(open_wmo) if open_wmo in order else None

    sty = show.style
    if "matched on" in show.columns:
        sty = sty.set_properties(subset=["matched on"],
                                 **{"background-color": "#fff3cd", "color": "#663c00"})
    if hl is not None:
        # explicit colors so the highlight holds in light and dark mode
        sty = sty.apply(lambda r: (["background-color:#c3ecd0; color:#0b6b3a"] * len(r)
                                   if r.name == hl else [""] * len(r)), axis=1)
    cap = "Select a row's checkbox (far left) to open that float ↓"
    if q.is_lookup:
        cap += "  ·  the highlighted **matched on** column shows what your search hit"
    st.caption(cap)
    key = f"matches_table_{ss.get(K.TABLE_VER, 0)}"
    st.dataframe(sty, width="stretch", height=220, hide_index=True, key=key,
                 on_select=functools.partial(_on_table, key),
                 selection_mode="single-row", column_config=_table_columns())
    if pin is not None and hl == 0 and open_wmo == pin:
        st.caption(f"Float {pin} was picked on the map, so it is pinned to the top; "
                   "the rest keep their order.")


def _table_columns():
    return {
        "wmo": st.column_config.TextColumn("wmo"),
        "status": st.column_config.TextColumn(
            "status", help=f"Active = this float reported a profile within the last "
                           f"{config.ACTIVE_DAYS} days. Argo floats surface about every "
                           "10 days, so a longer gap almost always means the float has "
                           "stopped reporting. From the index, refreshed daily."),
        "last profile": st.column_config.DatetimeColumn(
            "last profile", format="YYYY-MM-DD",
            help="Date of the most recent profile this float reported."),
        "profiles": st.column_config.NumberColumn(
            "profiles", format="%d",
            help="How many profiles (dives) this float has reported. A long record "
                 "means more history to plot; the Raw section pulls these one cycle "
                 "at a time."),
        "km away": st.column_config.NumberColumn(
            "km away", format="%.0f km",
            help="Great-circle distance from your search point to this float's last "
                 "known fix. The float has drifted since, so treat it as approximate."),
        "matched on": st.column_config.TextColumn(
            "matched on", help="Which identifier your search hit: a sensor serial, "
                               "the float serial, or the WMO."),
    }


def _on_picker():
    st.session_state[K.OPEN] = st.session_state.get(K.PICKER)
    bump_table()


def _picker(wmos):
    ss = st.session_state
    if not wmos:
        return None
    ss[K.PICKER] = ss.get(K.OPEN)
    st.selectbox("Select a float (WMO) to inspect", wmos, key=K.PICKER, index=None,
                 placeholder="Choose a float to load its profile", on_change=_on_picker,
                 help="Or click a row's checkbox in the Matches table above, or a dot "
                      "on the map. The profile is fetched from the GDAC only once you "
                      "pick a float, so search results appear instantly.")
    if not ss.get(K.OPEN):
        st.info("Pick a float to load its profile: click a dot on the map, a row's "
                "checkbox in the table, or use the selector. Nothing is downloaded "
                "until you choose one, so your search results stay instant.")
        return None
    return ss[K.OPEN]
