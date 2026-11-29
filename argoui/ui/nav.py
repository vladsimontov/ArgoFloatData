"""The app's st.Page objects, kept per session so pages can link to each
other without importing the app module. (A module-level dict would be shared
by every visitor's session, and page titles carry per-session counts.)"""

import streamlit as st

from .state import K

_KEY = "_nav_pages"


def register(pages):
    st.session_state[_KEY] = pages


def page(name):
    return st.session_state.get(_KEY, {}).get(name)


def go_float(wmo):
    """Show the float page for `wmo`, with the float named in the URL. A
    no-op when pages are not registered (a page rendered on its own in tests).
    switch_page resets every query parameter it is not given, so the
    watchlist rides along explicitly."""
    target = page("float")
    if target is not None:
        params = {"wmo": str(wmo)}
        watch = st.session_state.get(K.WATCH) or []
        if watch:
            params["watch"] = ".".join(watch)
        st.switch_page(target, query_params=params)


def link(name, label, icon=None):
    target = page(name)
    if target is not None:
        st.page_link(target, label=label, icon=icon)
