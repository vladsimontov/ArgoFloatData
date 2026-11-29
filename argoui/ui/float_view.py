"""The float page: one float, full screen, with its sections.

The section selector is a keyed segmented control rather than st.tabs:
st.tabs forgets the open tab whenever a rerun changes anything inside a tab
(streamlit#6257), which bounced users back to Overview on every toggle. A
keyed control keeps its selection in session state, deep links can set it,
and only the open section runs.
"""

import os

import pandas as pd
import streamlit as st

from .. import config, gdac
from . import nav, services, sidebar
from .sections import overlay, overview, profile, raw, tech, trajectory, ts
from .state import K, add_to_compare, remember, sync_watch_param, toggle_watch

SECTIONS = {
    "Overview": overview.render,
    "Trajectory": trajectory.render,
    "Profile & Trend": profile.render,
    "Multi-parameter": overlay.render,
    "T-S": ts.render,
    "Tech": tech.render,
    "Raw": raw.render,
}


def render():
    cat = services.catalog()
    wmo = _resolve(cat)
    sidebar.watchlist(cat)
    sidebar.footer()
    nav.link("explore", "Back to results", icon=":material/arrow_back:")
    if wmo is None:
        st.title("Float")
        st.info("No float is open. On the Explore page, click a float on the map, tick "
                "its row in the table, or type its WMO in the search box.")
        return
    if st.query_params.get("wmo") != wmo:
        st.query_params["wmo"] = wmo      # the address bar is a shareable link
    sync_watch_param()
    share = _header(cat, wmo)
    f = _load(cat, wmo)
    if f is not None:
        section = remember(st.segmented_control, "View", list(SECTIONS), key=K.SECTION,
                           default="Overview", valid=lambda s: s in SECTIONS,
                           required=True, label_visibility="collapsed")
        SECTIONS[section](cat, f)
    _fill_share(share, wmo)


def _resolve(cat):
    """The float to show: the URL's ?wmo= when it names one (a shared link,
    or the browser's back and forward buttons), else the open float."""
    ss = st.session_state
    linked = str(st.query_params.get("wmo") or "").strip()
    if linked and linked != ss.get(K.OPEN) and cat.has(linked):
        ss[K.OPEN] = linked
    wmo = ss.get(K.OPEN)
    return wmo if wmo and cat.has(wmo) else None


def _summary(cat, wmo):
    """'BGC · coriolis · PROVOR_III · ASBANUK · active, last profile 2026-11-27'."""
    r = cat.row(wmo)
    bits = []
    for key in ("type", "dac", "platform_type", "project_name"):
        v = r.get(key) if r is not None else None
        if v is not None and not pd.isna(v) and str(v).strip() not in ("", "-"):
            bits.append(str(v).strip())
    status = cat.status(wmo, services.today())
    last = r["last"] if r is not None else pd.NaT
    bits.append(status + (f", last profile {last:%Y-%m-%d}" if pd.notna(last) else ""))
    return " · ".join(bits)


def _header(cat, wmo):
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        st.title(f"Float {wmo}")
        st.caption(_summary(cat, wmo))
    with c2, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
        watching = wmo in st.session_state.get(K.WATCH, [])
        st.button("Watching" if watching else "Watch", key="watch_toggle",
                  icon=":material/star:" if watching else ":material/star_border:",
                  on_click=toggle_watch, args=(wmo,),
                  help=("Remove from your watchlist." if watching else
                        "Add to your watchlist in the sidebar, with a status light. The "
                        "list rides in the page URL, so a bookmark keeps it."))
        st.button("Add to Compare List", icon=":material/playlist_add:",
                  key="add_compare", on_click=add_to_compare, args=(wmo,),
                  help="Collects up to 3 floats for the Compare floats page.")
        return st.popover("Share", icon=":material/share:")


def _fill_share(share, wmo):
    """Written last, once the open section has put its parameter in the URL."""
    base = getattr(st.context, "url", None) or f"{config.APP_URL}/float"
    var = st.query_params.get("var")
    with share:
        st.code(f"{base}?wmo={wmo}" + (f"&var={var}" if var else ""), language=None)
        st.caption("This link opens this float (and parameter) for anyone.")


def _load(cat, wmo):
    """The float's profile file from the local cache or, on first view, the
    GDAC with a progress bar. Returns an ArgoFloat, or None after an error."""
    rel = gdac.profile_rel(cat.row(wmo), wmo)
    name = os.path.basename(rel)
    if not gdac.cached_size(services.root(), rel):
        note = st.empty()
        note.info(f"Fetching this float's data from the Argo GDAC (`{name}`); it is "
                  "cached after the first load.")
        bar = st.progress(0.0, text=f"Contacting the GDAC for {name}…")
        last = [-1.0]

        def tick(done, total):
            # whole-percent steps, so the bar does not flood the websocket
            if total:
                frac = min(done / total, 1.0)
                if frac - last[0] >= 0.01 or frac >= 1.0:
                    last[0] = frac
                    bar.progress(frac, text=f"Downloading {name} · {done / 1e6:.1f} of "
                                            f"{total / 1e6:.1f} MB")
            elif done / 1e6 - last[0] >= 0.5:
                last[0] = done / 1e6
                bar.progress(0.0, text=f"Downloading {name} · {done / 1e6:.1f} MB so far")

        status = services.fetch(rel, progress=tick)
        bar.empty()
        if status is gdac.Fetch.UNREACHABLE:
            note.error("Couldn't reach the Argo GDAC to download this float's data. This "
                       "looks like a connection problem, not a missing file. Please try "
                       "again in a moment.")
            return None
        if status is gdac.Fetch.MISSING:
            note.error(f"The GDAC has no data file at `{rel}` for this float. It may not "
                       "have reported profiles yet, or its data lives under a different "
                       "name.")
            return None
        note.empty()
    with st.spinner("Reading the float's profile file…"):
        return services.load_float(cat, wmo, rel)
