"""The per-float view: actions, the on-demand download, and the sections.

The section selector is a keyed segmented control rather than st.tabs:
st.tabs forgets the open tab whenever a rerun changes anything inside a tab
(streamlit#6257), which bounced users back to Overview on every toggle. A
keyed control keeps its selection in session state, deep links can set it,
and only the open section runs.
"""

import os

import streamlit as st

from .. import gdac
from . import services, theme
from .sections import overlay, overview, profile, raw, tech, trajectory, ts
from .state import K, add_to_compare, remember, toggle_watch

SECTIONS = {
    "Overview": overview.render,
    "Trajectory": trajectory.render,
    "Profile & Trend": profile.render,
    "Overlay": overlay.render,
    "T-S": ts.render,
    "Tech": tech.render,
    "Raw": raw.render,
}


def render(cat, wmo):
    if st.query_params.get("wmo") != wmo:
        st.query_params["wmo"] = wmo      # the address bar is a shareable link
    _actions(wmo)
    f = _load(cat, wmo)
    if f is None:
        return
    section = remember(st.segmented_control, "View", list(SECTIONS), key=K.SECTION,
                       default="Overview", valid=lambda s: s in SECTIONS,
                       required=True, label_visibility="collapsed")
    if st.session_state.get("_focus_wmo") != wmo:
        # land the viewport on the float, wherever it was opened from
        st.session_state["_focus_wmo"] = wmo
        theme.scroll_to([".st-key-float_tab"], wmo)
    SECTIONS[section](cat, f)


def _actions(wmo):
    c1, c2, c3 = st.columns([2.4, 1, 1], vertical_alignment="center")
    c1.caption(":material/link: This view is linkable: the page URL names this float. "
               "Copy it from the address bar to share.")
    watching = wmo in st.session_state.get(K.WATCH, [])
    c2.button("★ Watching · remove" if watching else "☆ Watch this float",
              key="watch_toggle", on_click=toggle_watch, args=(wmo,), width="stretch",
              help="Watched floats appear in the sidebar with a status light. The "
                   "list rides in the page URL, so a bookmark keeps it.")
    c3.button("Add to Compare List", icon=":material/playlist_add:", key="add_compare",
              on_click=add_to_compare, args=(wmo,), width="stretch",
              help="Collects up to 3 floats; the Compare floats page shows how many "
                   "are on the list and plots them side by side when you open it.")


def _load(cat, wmo):
    """The float's profile file from the local cache or, on first view, the
    GDAC with a progress bar. Returns an ArgoFloat, or None after an error."""
    rel = gdac.profile_rel(cat.row(wmo), wmo)
    name = os.path.basename(rel)
    size = gdac.cached_size(services.root(), rel)
    if size:
        st.caption(f"✓ {name} is already cached here ({size / 1e6:.1f} MB), no "
                   "download needed.")
    else:
        note = st.empty()
        note.info(f"Fetching this float's data from the Argo GDAC on demand (`{name}`), "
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
            note.error("Couldn't reach the Argo GDAC to download this float's data. "
                       "This looks like a connection problem, not a missing file. "
                       "Please try again in a moment.")
            return None
        if status is gdac.Fetch.MISSING:
            note.error(f"The GDAC has no data file at `{rel}` for this float. It may "
                       "not have reported profiles yet, or its data lives under a "
                       "different name.")
            return None
        note.caption(f"✓ Downloaded {name} "
                     f"({gdac.cached_size(services.root(), rel) / 1e6:.1f} MB) from the "
                     "GDAC; cached for next time.")
    with st.spinner("Reading the float's profile file…"):
        return services.load_float(cat, wmo, rel)
