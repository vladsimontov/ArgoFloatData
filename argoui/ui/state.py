"""Session state in one place: the keys, widgets that remember their value,
deep links, the open float, the watchlist and the compare cart."""

import streamlit as st

from ..config import COMPARE_MAX


class K:
    """Session-state keys shared across modules."""

    SEARCH = "q_box"             # sidebar WMO/serial box
    OPEN = "open_wmo"            # the open float: the single source of truth
    GOTO = "_goto_float"         # set by callbacks: show the float page next run
    TABLE_VER = "_tbl_ver"       # results-table key version (clears stale ticks)
    SHOWN = "_shown"             # results-table order as last displayed
    SECTION = "float_tab"        # per-float section selector
    PARAM = "param_pick"         # parameter on Profile & Trend
    VIEW = "data_view"           # Real-time / QC-filtered / Adjusted
    WATCH = "watchlist"
    COMPARE = "cmp_list"
    PENDING_VAR = "_pending_var"          # ?var= waiting for Profile & Trend
    PENDING_CMP_VAR = "_pending_cmp_var"  # ?var= waiting for the Compare page


def remember(widget, label, *args, key, default=None, valid=None, **kwargs):
    """Render a keyed widget whose value survives runs that do not draw it.

    Streamlit drops a widget's state at the end of any run that skipped it (a
    hidden section, another page). The value is mirrored in a plain key and
    restored before the widget is created; it is never passed as a default,
    so the "default value and Session State" warning cannot fire. `valid`
    rejects a remembered value that no longer fits (a parameter the newly
    opened float lacks), falling back to `default`."""
    ss = st.session_state
    mirror = f"_kept_{key}"
    if key not in ss:
        ss[key] = ss.get(mirror, default)
    if valid is not None and not valid(ss[key]):
        ss[key] = default
    value = widget(label, *args, key=key, **kwargs)
    ss[mirror] = value
    return value


def remembered(key, default=None):
    """A remember()-ed widget's value even on runs that do not draw it."""
    ss = st.session_state
    return ss.get(key, ss.get(f"_kept_{key}", default))


def _ids(text, limit=None):
    """WMOs from a dotted URL list, de-duplicated (each becomes a keyed button)."""
    out = [w.strip() for w in str(text or "").replace(",", ".").split(".")]
    return list(dict.fromkeys(w for w in out if w.isdigit()))[:limit]


def apply_deep_links(cat):
    """Read the URL once per session: ?wmo= (and ?var=) open that float's
    page (old links on the Explore page included), ?wmos= (and ?var=) fill
    the compare list, ?watch= restores the watchlist."""
    ss = st.session_state
    if ss.get("_deep_links_read"):
        return
    ss["_deep_links_read"] = True
    qp = st.query_params
    var = str(qp.get("var") or "").strip().upper()
    watch = _ids(qp.get("watch"))
    if watch:
        ss[K.WATCH] = watch
    wmos = _ids(qp.get("wmos"), COMPARE_MAX)
    if wmos:
        ss[K.COMPARE] = wmos
        if var:
            ss[K.PENDING_CMP_VAR] = var
    wmo = str(qp.get("wmo") or "").strip()
    if wmo and cat.has(wmo):
        open_float(wmo)
        if var:
            ss[K.PENDING_VAR] = var
            ss[K.SECTION] = "Profile & Trend"


def bump_table():
    st.session_state[K.TABLE_VER] = st.session_state.get(K.TABLE_VER, 0) + 1


def open_float(wmo):
    """Open a float's page from anywhere (map, table, chips, watchlist,
    links). Safe in callbacks: the app switches pages at the start of the
    next run, since st.switch_page cannot run inside a callback. The search
    is left alone, so the back button returns to the same results."""
    st.session_state[K.OPEN] = str(wmo)
    st.session_state[K.GOTO] = True
    bump_table()


def sync_watch_param():
    """Keep ?watch= in the address bar, so a bookmark keeps the watchlist."""
    value = ".".join(st.session_state.get(K.WATCH, []))
    if value and st.query_params.get("watch") != value:
        st.query_params["watch"] = value
    elif not value and "watch" in st.query_params:
        st.query_params.pop("watch")


def toggle_watch(wmo):
    wl = st.session_state.setdefault(K.WATCH, [])
    wmo = str(wmo)
    if wmo in wl:
        wl.remove(wmo)
    else:
        wl.append(wmo)
    sync_watch_param()


def add_to_compare(wmo):
    """A cart, not a redirect: the nav item's count ticks up and the user
    opens the Compare page when ready."""
    cl = st.session_state.setdefault(K.COMPARE, [])
    wmo = str(wmo)
    if wmo in cl:
        st.toast(f"Float {wmo} is already on the compare list ({len(cl)} of "
                 f"{COMPARE_MAX}).", icon=":material/playlist_add_check:")
    elif len(cl) >= COMPARE_MAX:
        st.toast(f"The compare list is full ({COMPARE_MAX} floats). Edit it on the "
                 "Compare page.", icon=":material/playlist_remove:")
    else:
        cl.append(wmo)
        st.toast(f"Added float {wmo} to the compare list ({len(cl)} of "
                 f"{COMPARE_MAX}).", icon=":material/playlist_add:")


def selection(state):
    """The `selection` mapping of a dataframe or pydeck widget state."""
    if state is None:
        return {}
    sel = state.get("selection") if isinstance(state, dict) else getattr(state, "selection", None)
    return sel or {}
